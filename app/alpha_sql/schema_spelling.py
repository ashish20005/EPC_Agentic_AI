"""Conservative schema spelling repair, restricted to the projection phrase."""
import re
from rapidfuzz.distance import DamerauLevenshtein
from app.database.project_profile import projection_registry


def normalize_projection(question, schema, *, allow_short_filter_label_typo=False):
    # Literal values after filter introducers and quoted text are never schema
    # corrections. The original question is retained by the semantic contract.
    stop=re.search(r"\b(?:where|for|with|whose|having|is|equals|named)\b|[='\"]",question,re.I)
    end=stop.start() if stop else len(question)
    head=question[:end]
    tokens=list(re.finditer(r'[A-Za-z_]+',head))
    registry=[(a.casefold().replace('_',' '),column) for aliases,column in projection_registry(schema) for a in aliases]
    edits=[];used=set()
    for size in range(4,0,-1):
        for i in range(len(tokens)-size+1):
            positions=set(range(i,i+size))
            if positions & used:continue
            first,last=tokens[i],tokens[i+size-1]
            raw=head[first.start():last.end()]
            text=raw.casefold().replace('_',' ')
            variants=[text]
            if text.endswith('s') and not text.endswith('ss'):variants.append(text[:-1])
            exact=[(a,c) for a,c in registry if text==a]
            if exact:used|=positions;continue
            best_by_column={}
            for alias,column in registry:
                if len(alias.split())!=size:continue
                distance=min(DamerauLevenshtein.distance(v,alias) for v in variants)
                ratio=1-distance/max(len(text),len(alias),1)
                minimum_text_length = 3 if allow_short_filter_label_typo else 4
                if distance>1 or len(text)<minimum_text_length or ratio<(.75 if size==1 else .88):continue
                # Very short field labels such as ``id`` or ``key`` are too
                # ambiguous to repair from a one-edit guess. This relaxed
                # path is used only after an explicit filter introducer and
                # still requires a longer, distinctive live-schema alias.
                if allow_short_filter_label_typo and size == 1 and len(alias.replace(' ', '')) < 4:
                    continue
                candidate=(ratio,alias)
                if candidate>best_by_column.get(column,(-1,'')):best_by_column[column]=candidate
            ranked=sorted(set(best_by_column.values()),reverse=True)
            if not ranked or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.10):continue
            edits.append((first.start(),last.end(),raw,ranked[0][1]))
            used|=positions
    normalized=question
    for start,end,raw,replacement in sorted(edits,reverse=True):
        normalized=normalized[:start]+replacement+normalized[end:]
    return normalized, [f'Interpreted schema label {raw!r} as {replacement!r}.' for _,_,raw,replacement in sorted(edits)]
