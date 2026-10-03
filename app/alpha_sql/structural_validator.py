"""Structural SQLite validation using SQLGlot scopes and schema lineage."""
from __future__ import annotations

from functools import cached_property
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope
from app.alpha_sql.table_contract import contract_schema


def mandatory_atoms(node):
    if node is None:
        return []
    if isinstance(node, (exp.Where, exp.Having, exp.Paren)):
        return mandatory_atoms(node.this)
    if isinstance(node, exp.And):
        return mandatory_atoms(node.left)+mandatory_atoms(node.right)
    if isinstance(node, exp.Or):
        left=mandatory_atoms(node.left); right={n.sql() for n in mandatory_atoms(node.right)}
        return [n for n in left if n.sql() in right]
    if isinstance(node, exp.Not):
        return []
    return [node]


class SQLStructure:
    def __init__(self, sql, schema=None):
        self.tree=sqlglot.parse_one(sql,read='sqlite')
        self.schema=dict((schema or contract_schema())['tables'])
        for metadata in ('sqlite_master','sqlite_schema'):
            self.schema.setdefault(metadata,{'columns':[{'column_name':c} for c in ('type','name','tbl_name','rootpage','sql')], 'foreign_keys':[]})
        self.scopes=list(traverse_scope(self.tree))
        self.by_expression={id(s.expression):s for s in self.scopes}
        self.edges=set()
        self.primary=set()
        for table,info in self.schema.items():
            for column in info['columns']:
                if column.get('primary_key'): self.primary.add((table,column['column_name']))
            for fk in info.get('foreign_keys',[]):
                a=(table,fk['from_column']); b=(fk['referenced_table'],fk['referenced_column'])
                self.edges.add(frozenset((a,b)))

    def resolve_column(self,column,scope,seen=frozenset()):
        marker=(id(scope),column.sql())
        if marker in seen: return column.copy()
        seen=seen|{marker}
        sources=scope.selected_sources
        if column.table:
            source=sources.get(column.table)
            if source is None:
                if scope.parent and scope.can_be_correlated:
                    return self.resolve_column(column,scope.parent,seen)
                return column.copy()
            sources={column.table:source}
        found=[]
        for alias,(_,source) in sources.items():
            if isinstance(source,exp.Table):
                names={c['column_name'] for c in self.schema.get(source.name,{}).get('columns',[])}
                if column.name in names:
                    found.append(exp.column(column.name,table=source.name))
            elif isinstance(source,Scope):
                for projection in source.expression.selects:
                    if projection.alias_or_name==column.name:
                        value=projection.this if isinstance(projection,exp.Alias) else projection
                        found.append(self.expand(value,source,seen))
                    elif isinstance(projection,exp.Star) or (isinstance(projection,exp.Column) and projection.is_star):
                        found.append(self.resolve_column(exp.column(column.name,table=projection.table or None),source,seen))
        if len(found)==1: return found[0]
        if not found and scope.parent and scope.can_be_correlated:
            return self.resolve_column(column,scope.parent,seen)
        return column.copy()

    def expand(self,node,scope,seen=frozenset()):
        return node.transform(lambda item:self.resolve_column(item,scope,seen) if isinstance(item,exp.Column) else item,copy=True)

    def origins(self,node,scope):
        return {(c.table,c.name) for c in self.expand(node,scope).find_all(exp.Column) if c.table in self.schema}

    def linked(self,a,b,scope):
        left=self.origins(a,scope);right=self.origins(b,scope)
        return any(frozenset((x,y)) in self.edges or (x==y and x in self.primary) for x in left for y in right)

    def join_errors(self):
        errors=[]
        for scope in self.scopes:
            select=scope.expression
            if not isinstance(select,exp.Select): continue
            source=select.args.get('from_')
            prior={source.this.alias_or_name} if source else set()
            for join in select.args.get('joins',[]):
                alias=join.this.alias_or_name
                atoms=mandatory_atoms(join.args.get('on'))
                valid=False
                for atom in atoms:
                    if not isinstance(atom,exp.EQ) or not isinstance(atom.left,exp.Column) or not isinstance(atom.right,exp.Column):continue
                    a,b=atom.left,atom.right
                    connects=(a.table==alias and b.table in prior) or (b.table==alias and a.table in prior)
                    if connects and self.linked(a,b,scope): valid=True
                for identifier in join.args.get('using',[]):
                    if any(self.linked(exp.column(identifier.name,table=alias),exp.column(identifier.name,table=old),scope) for old in prior): valid=True
                relation=scope.selected_sources.get(alias,(None,None))[1]
                scalar=isinstance(relation,Scope) and not relation.expression.args.get('group') and any(isinstance(n,exp.AggFunc) for n in relation.expression.walk())
                if not valid and not scalar:
                    errors.append(f"Structural join error: {alias} is not connected to an existing relation by a declared key relationship.")
                prior.add(alias)
        return errors

    def guaranteed_predicates(self,scope,seen=frozenset()):
        if id(scope) in seen:return []
        seen=seen|{id(scope)}
        select=scope.expression
        if isinstance(select,exp.SetOperation):
            branches=[self.guaranteed_predicates(s,seen) for s in scope.union_scopes]
            return [p for p in branches[0] if all(p in b for b in branches[1:])] if branches else []
        result=[]
        atoms=mandatory_atoms(select.args.get('where'))+mandatory_atoms(select.args.get('having'))
        optional={j.this.alias_or_name for j in select.args.get('joins',[]) if j.side.upper() in ('LEFT','FULL')}
        for join in select.args.get('joins',[]):
            if not join.side or join.side.upper()=='INNER': atoms+=mandatory_atoms(join.args.get('on'))
        for alias,(_,source) in scope.selected_sources.items():
            if isinstance(source,Scope) and alias not in optional:
                result+=self.guaranteed_predicates(source,seen)
        operators={exp.EQ:'=',exp.NEQ:'!=',exp.GT:'>',exp.GTE:'>=',exp.LT:'<',exp.LTE:'<=',exp.Like:'LIKE'}
        # Mandatory column = column atoms (inner JOIN ON / WHERE) hold on every
        # result row, so a filter on one side also holds on the other side.
        equal_pairs=[]
        for atom in atoms:
            if isinstance(atom,exp.EQ) and isinstance(atom.left,exp.Column) and isinstance(atom.right,exp.Column):
                equal_pairs.append((self.origins(atom.left,scope),self.origins(atom.right,scope)))
            if type(atom) in operators:
                column,value=atom.left,atom.right
                operator=operators[type(atom)]
                if isinstance(column,exp.Literal) and isinstance(value,exp.Column):
                    column,value=value,column
                    operator={'>':'<','<':'>','>=':'<=','<=':'>='}.get(operator,operator)
                if isinstance(column,exp.Column) and isinstance(value,exp.Literal):
                    result.extend((t,c,operator,value.this) for t,c in self.origins(column,scope))
                if isinstance(column, (exp.Lower, exp.Upper)) and isinstance(column.this, exp.Column) and isinstance(value, exp.Literal):
                    result.extend((t, c, operator + 'CI', value.this.casefold()) for t, c in self.origins(column, scope))
            elif isinstance(atom,exp.In) and isinstance(atom.args.get('query'),exp.Subquery):
                # x IN (SELECT y FROM t WHERE p): every kept x equals a y from a
                # t row satisfying p, like a correlated EXISTS on x = y.
                child=self.by_expression.get(id(atom.args['query'].this))
                if child and len(child.expression.selects)==1:
                    result+=self.guaranteed_predicates(child,seen)
                    equal_pairs.append((self.origins(atom.this,scope),self.origins(child.expression.selects[0],child)))
            elif isinstance(atom,exp.In) and all(isinstance(v,exp.Literal) for v in atom.expressions):
                result.extend((t,c,'IN',tuple(v.this for v in atom.expressions)) for t,c in self.origins(atom.this,scope))
            elif isinstance(atom,exp.Exists):
                child=self.by_expression.get(id(atom.this))
                if child:
                    correlations=[n for n in mandatory_atoms(child.expression.args.get('where')) if isinstance(n,exp.EQ) and isinstance(n.left,exp.Column) and isinstance(n.right,exp.Column)]
                    local=set(child.selected_sources)
                    if any((n.left.table in local)!=(n.right.table in local) and self.linked(n.left,n.right,child) for n in correlations):
                        result+=self.guaranteed_predicates(child,seen)
        return self.close_over_equalities(result,equal_pairs)

    @staticmethod
    def close_over_equalities(predicates,equal_pairs):
        """Copy each predicate to every column proven equal to its column."""
        parent={}
        def find(node):
            parent.setdefault(node,node)
            while parent[node]!=node:
                parent[node]=parent[parent[node]]
                node=parent[node]
            return node
        for left,right in equal_pairs:
            for a in left:
                for b in right:
                    parent[find(a)]=find(b)
        groups={}
        for node in list(parent):
            groups.setdefault(find(node),set()).add(node)
        closed=list(predicates)
        for table,column,operator,value in predicates:
            for other in groups.get(find((table,column)),()) if (table,column) in parent else ():
                item=(other[0],other[1],operator,value)
                if item not in closed:
                    closed.append(item)
        return closed

    def guaranteed_links(self, scope, seen=frozenset()):
        if id(scope) in seen:return set()
        seen=seen|{id(scope)}
        if isinstance(scope.expression, exp.SetOperation):
            branches=[self.guaranteed_links(s,seen) for s in scope.union_scopes]
            return set.intersection(*branches) if branches else set()
        atoms=mandatory_atoms(scope.expression.args.get('where'))
        for join in scope.expression.args.get('joins',[]):
            atoms+=mandatory_atoms(join.args.get('on'))
        links=set()
        for atom in atoms:
            if isinstance(atom,exp.EQ) and isinstance(atom.left,exp.Column) and isinstance(atom.right,exp.Column):
                links.update(frozenset((a,b)) for a in self.origins(atom.left,scope) for b in self.origins(atom.right,scope))
            if isinstance(atom,exp.Exists):
                child=self.by_expression.get(id(atom.this))
                if child:links.update(self.guaranteed_links(child,seen))
            if isinstance(atom,exp.In) and isinstance(atom.args.get('query'),exp.Subquery):
                # x IN (SELECT y FROM t ...) links x to y, like EXISTS on x = y.
                child=self.by_expression.get(id(atom.args['query'].this))
                if child and len(child.expression.selects)==1:
                    links.update(self.guaranteed_links(child,seen))
                    links.update(frozenset((a,b)) for a in self.origins(atom.this,scope) for b in self.origins(child.expression.selects[0],child))
        for _,source in scope.selected_sources.values():
            if isinstance(source,Scope):links.update(self.guaranteed_links(source,seen))
        return links

    def derived_matches(self,output,projection,scope):
        value=projection.this if isinstance(projection,exp.Alias) else projection
        value=self.expand(value,scope)
        while isinstance(value,(exp.Coalesce,exp.Round,exp.Paren)):
            value=value.this
        expected=sqlglot.parse_one(output.expression,read='sqlite')
        return value.sql(normalize=True)==expected.sql(normalize=True)

    def validate(self,intent,check_entities=True):
        errors=self.join_errors()
        if not self.scopes:return ['Structural validation could not identify a SELECT scope.']
        root=self.scopes[-1]
        proven=self.guaranteed_predicates(root)
        # A filtered child record and requested parent fields require their
        # direct declared key relationship, not an alternate shared ancestor.
        output_tables={intent.column_owners.get(c) for c in intent.required_output_columns} | set(intent.required_full_row_tables)
        links=self.guaranteed_links(root)
        for requirement in intent.required_filters:
            child=requirement.column.split('.')[0]
            for fk in self.schema.get(child,{}).get('foreign_keys',[]):
                parent=fk['referenced_table']
                edge=frozenset(((child,fk['from_column']),(parent,fk['referenced_column'])))
                if parent in output_tables and edge not in links:
                    errors.append(f"Structural relationship error: preserve {child}.{fk['from_column']} = {parent}.{fk['referenced_column']}; shared ancestor membership does not identify the requested record.")
        entity_columns={e.qualified_column for e in intent.entity_filters}
        # Values a parser only guessed are soft (scored in wrench_contract),
        # never structural requirements; that includes their other fields.
        guessed_columns={e.qualified_column for e in intent.entity_filters if not getattr(e,'explicit',True)}
        guessed_columns|={f'{t}.{c}' for e in intent.entity_filters if not getattr(e,'explicit',True)
                          for t,c,_ in getattr(e,'alternative_columns',())}
        for predicate in intent.predicates:
            if predicate.column in entity_columns and not check_entities:continue
            if predicate.column in guessed_columns:continue
            if '.' in predicate.column:table,column=predicate.column.split('.',1)
            else:column=predicate.column;table=intent.column_owners.get(column)
            if not table:continue
            value=predicate.value
            expected=(table,column,predicate.operator,value)
            casefold_expected = (table, column, predicate.operator + 'CI', value.casefold()) if isinstance(value, str) else None
            if expected not in proven and casefold_expected not in proven:
                errors.append(f"Structural filter error: required predicate {predicate.column} {predicate.operator} {value!r} is not guaranteed by the result query.")
        for scope in self.scopes:
            query=scope.expression
            if query.args.get('order') and intent.ordering is None:
                errors.append('Structural ranking error: ORDER BY was not requested.')
            if query.args.get('limit') and intent.limit is None and not (intent.require_top_expense_categories or intent.require_lowest_vendor_active_project_stage):
                # EXISTS LIMIT 1 is redundant but does not change eligibility.
                if not isinstance(query.parent,exp.Exists):errors.append('Structural ranking error: LIMIT was not requested.')
        def result_scopes(scope):
            if isinstance(scope.expression,exp.SetOperation):
                return [leaf for branch in scope.union_scopes for leaf in result_scopes(branch)]
            return [scope]
        leaves=result_scopes(root)
        views=[(projection,scope) for scope in leaves for projection in scope.expression.selects]
        projections=list(root.expression.selects)
        if intent.require_exact_direct_projection:
            permitted={(intent.column_owners.get(c),c) for c in intent.required_output_columns}
            for projection,scope in views:
                if projection.is_star or (not (self.origins(projection,scope)&permitted) and not any(self.derived_matches(o,projection,scope) for o in intent.derived_outputs)):
                    errors.append(f'Structural projection error: unrequested visible expression {projection.sql()}.')
        for output in intent.derived_outputs:
            if not any(self.derived_matches(output,p,scope) for p,scope in views):
                errors.append(f'Structural output error: required expression {output.expression} is not a separate final output.')
        for column in intent.required_output_columns:
            owner=intent.column_owners.get(column)
            if not owner or '.' in column:continue
            if not any(p.is_star or (owner,column) in self.origins(p,scope) for p,scope in views):
                errors.append(f'Structural output error: missing source value {owner}.{column}; aliases and NULL placeholders do not satisfy it.')
        # An aggregate must be computed before another many-side branch can
        # multiply its source rows. A preaggregated CTE is safe at its own scope.
        for scope in self.scopes:
            query=scope.expression
            if not isinstance(query,exp.Select):continue
            base_tables={s.name for _,s in scope.selected_sources.values() if isinstance(s,exp.Table)}
            for aggregate in query.find_all(exp.AggFunc):
                if aggregate.find_ancestor(exp.Select) is not query:continue
                origins=self.origins(aggregate,scope)
                for table,column in origins:
                    for fk in self.schema[table].get('foreign_keys',[]):
                        siblings={t for t in base_tables-{table} if any(f['referenced_table']==fk['referenced_table'] for f in self.schema[t].get('foreign_keys',[]))}
                        if siblings and isinstance(aggregate,(exp.Sum,exp.Avg,exp.Count)):
                            errors.append(f'Structural grain error: aggregate of {table}.{column} can be multiplied by sibling relation(s) {", ".join(sorted(siblings))}; preaggregate at the required grain.')
            for spec in intent.aggregates:
                for aggregate in query.find_all(exp.AggFunc):
                    if aggregate.find_ancestor(exp.Select) is not query:continue
                    if self.expand(aggregate,scope).sql(normalize=True)!=sqlglot.parse_one(f'{spec.function}({spec.column})').sql(normalize=True):continue
                    groups=query.args.get('group')
                    group_origins=set().union(*(self.origins(g,scope) for g in groups.expressions)) if groups else set()
                    for grain in spec.grain:
                        owner,column=grain.split('.',1)
                        if not any((owner,column)==g or frozenset(((owner,column),g)) in self.edges for g in group_origins):
                            errors.append(f'Structural grain error: {spec.function}({spec.column}) must group by {grain}.')
        return list(dict.fromkeys(errors))


def validate_structure(sql,intent,check_entities=True):
    try:
        return SQLStructure(sql).validate(intent,check_entities)
    except (sqlglot.errors.SqlglotError,ValueError,KeyError,RecursionError) as error:
        return [f'Structural validation failed: {error}']
