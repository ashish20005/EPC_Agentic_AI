import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import {
  checkBackendHealth,
  routeChatMessage,
  searchAlphaSQL,
  selectCandidate,
} from "./api";

import "./App.css";


function createChatId() {
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.randomUUID === "function"
  ) {
    return crypto.randomUUID();
  }

  return (
    `chat-${Date.now()}-` +
    Math.random().toString(36).slice(2, 10)
  );
}


function createEmptyChat() {
  return {
    id: createChatId(),
    title: "New chat",
    messages: [],
    contextHistory: [],
    searchId: null,
    candidates: [],
    queryElapsedMs: null,
    rolloutsCompleted: null,
  };
}


function makeChatTitle(text) {
  const compact = text.trim().split(/\s+/).join(" ");

  if (!compact) {
    return "New chat";
  }

  return compact.length <= 42
    ? compact
    : `${compact.slice(0, 39).trimEnd()}...`;
}


// Module-level so its reference never changes; memoised cards that receive
// it as a prop then skip re-rendering while the user types.
// Shared empty list: a fresh [] on every render would change hook
// dependencies and re-run the auto-scroll effect on each keystroke.
const EMPTY_LIST = [];


function getDisplayText(
  value,
  fallback = "An unexpected error occurred."
) {
  if (typeof value === "string") {
    return value;
  }

  if (value === null || value === undefined) {
    return fallback;
  }

  if (typeof value?.detail === "string") {
    return value.detail;
  }

  if (typeof value?.message === "string") {
    return value.message;
  }

  try {
    return JSON.stringify(value);
  } catch {
    return fallback;
  }
}


function App() {
  const initialChatRef = useRef(null);

  if (initialChatRef.current === null) {
    initialChatRef.current = createEmptyChat();
  }

  const [question, setQuestion] = useState("");
  const [chats, setChats] = useState(() => [
    initialChatRef.current,
  ]);
  const [activeChatId, setActiveChatId] = useState(
    () => initialChatRef.current.id
  );
  const [isSearching, setIsSearching] = useState(false);
  const [selectingRank, setSelectingRank] = useState(null);
  const [backendStatus, setBackendStatus] = useState("checking");

  const chatEndRef = useRef(null);
  const commandInputRef = useRef(null);
  const isSelecting = selectingRank !== null;

  const activeChat = useMemo(
    () =>
      chats.find((chat) => chat.id === activeChatId) ||
      chats[0] ||
      null,
    [chats, activeChatId]
  );

  const visibleChats = useMemo(
    () =>
      chats.filter((chat) =>
        chat.messages.some(
          (message) => message.type === "user"
        )
      ),
    [chats]
  );

  const messages = activeChat?.messages ?? EMPTY_LIST;
  const searchId = activeChat?.searchId ?? null;
  const candidates = activeChat?.candidates ?? EMPTY_LIST;
  const queryElapsedMs = activeChat?.queryElapsedMs ?? null;
  const rolloutsCompleted = activeChat?.rolloutsCompleted ?? null;


  const updateChat = (chatId, updater) => {
    setChats((currentChats) =>
      currentChats.map((chat) =>
        chat.id === chatId ? updater(chat) : chat
      )
    );
  };


  useEffect(() => {
    let cancelled = false;

    const refreshBackendStatus = async () => {
      const isHealthy = await checkBackendHealth();

      if (!cancelled) {
        setBackendStatus(
          isHealthy ? "connected" : "disconnected"
        );
      }
    };

    refreshBackendStatus();

    const intervalId = window.setInterval(
      refreshBackendStatus,
      30000
    );

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, []);


  useEffect(() => {
    const frameId = window.requestAnimationFrame(() => {
      chatEndRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "end",
      });
    });

    return () => window.cancelAnimationFrame(frameId);
  }, [
    activeChatId,
    messages,
    candidates,
    isSearching,
    isSelecting,
  ]);


  const formatElapsedTime = (milliseconds) => {
    if (
      milliseconds === null ||
      milliseconds === undefined ||
      !Number.isFinite(milliseconds)
    ) {
      return "";
    }

    const totalSeconds = milliseconds / 1000;

    if (totalSeconds < 60) {
      return `${totalSeconds.toFixed(1)}s`;
    }

    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds - minutes * 60;

    return `${minutes}m ${seconds.toFixed(1)}s`;
  };


  const runAlphaSQLSearch = async (
    resolvedQuestion,
    queryStartedAt,
    chatId,
    requestId
  ) => {
    updateChat(chatId, (chat) => ({
      ...chat,
      messages: [
        ...chat.messages.filter(
          (message) => !message.loading
        ),
        {
          type: "assistant",
          text: (
            "Searching the EPC database with Alpha-SQL. " +
            "Generating and validating your query."
          ),
          loading: true,
        },
      ],
    }));

    try {
      const result = await searchAlphaSQL(
        resolvedQuestion,
        requestId
      );

      const elapsedMs = Math.max(
        0,
        performance.now() - queryStartedAt
      );

      console.info("[EPC timing]", { requestId, stage: "browser_search_total", elapsedMs });

      const returnedCandidates = Array.isArray(
        result.candidates
      )
        ? result.candidates
        : [];

      const completedRollouts = Number.isFinite(
        Number(result.rollouts_completed)
      )
        ? Number(result.rollouts_completed)
        : null;

      setBackendStatus("connected");

      updateChat(chatId, (chat) => ({
        ...chat,
        queryElapsedMs: elapsedMs,
        rolloutsCompleted: completedRollouts,
        messages: [
          ...chat.messages.filter(
            (message) => !message.loading
          ),
          {
            type: returnedCandidates.length > 0
              ? "assistant"
              : "error",
            text: returnedCandidates.length > 0
              ? (
                  result.rollouts_completed === 0
                    ? "Query validated. Review the result below."
                    : result.stopped_at_time_limit
                      ? "Search stopped at the time limit after " +
                        `${result.rollouts_completed ?? 0} MCTS rollout(s). ` +
                        "Review the highest-scoring candidates found so far below."
                      : `Completed ${result.rollouts_completed ?? 0} ` +
                  "MCTS rollout(s). Review the validated " +
                  "candidates below."
                )
              : (
                  result.clarification || ("Alpha-SQL completed the search, but no valid SQL " +
                  "candidate was available for approval.")
                ),
          },
        ],
        searchId:
          returnedCandidates.length > 0 && result.search_id
            ? result.search_id
            : null,
        candidates:
          returnedCandidates.length > 0 && result.search_id
            ? returnedCandidates
            : [],
      }));
    } catch (error) {
      updateChat(chatId, (chat) => ({
        ...chat,
        messages: [
          ...chat.messages.filter(
            (message) => !message.loading
          ),
          {
            type: "error",
            text: getDisplayText(
              error?.message,
              "Alpha-SQL search failed."
            ),
          },
        ],
      }));
    }
  };


  const handleSubmit = async (event) => {
    event.preventDefault();

    const cleanedQuestion = question.trim();

    if (
      !cleanedQuestion ||
      isSearching ||
      isSelecting ||
      !activeChat
    ) {
      return;
    }

    const chatId = activeChat.id;
    const queryStartedAt = performance.now();
    const requestId = crypto.randomUUID();

    // Only stable conversational turns are sent back to /chat. UI status
    // messages, loading cards, candidate previews and SQL are deliberately
    // excluded so they cannot pollute follow-up understanding.
    const historySnapshot = (
      activeChat.contextHistory || []
    )
      .slice(-12)
      .map((item) => ({
        role: item.role,
        content: item.content,
      }));

    updateChat(chatId, (chat) => {
      const hasPreviousUserMessage = chat.messages.some(
        (message) => message.type === "user"
      );

      return {
        ...chat,
        title: hasPreviousUserMessage
          ? chat.title
          : makeChatTitle(cleanedQuestion),
        messages: [
          ...chat.messages,
          {
            type: "user",
            text: cleanedQuestion,
          },
          {
            type: "assistant",
            text: "Checking your request...",
            loading: true,
          },
        ],
        contextHistory: [
          ...(chat.contextHistory || []),
          {
            role: "user",
            content: cleanedQuestion,
          },
        ],
        candidates: [],
        searchId: null,
        queryElapsedMs: null,
        rolloutsCompleted: null,
      };
    });

    setQuestion("");
    setIsSearching(true);

    try {
      const chatResult = await routeChatMessage(
        cleanedQuestion,
        historySnapshot,
        requestId
      );

      setBackendStatus("connected");

      if (!chatResult.should_run_mcts) {
        const assistantReply = getDisplayText(
          chatResult.reply,
          "I could not generate a response."
        );

        updateChat(chatId, (chat) => ({
          ...chat,
          messages: [
            ...chat.messages.filter(
              (message) => !message.loading
            ),
            {
              type: "assistant",
              text: assistantReply,
            },
          ],
          contextHistory: [
            ...(chat.contextHistory || []),
            {
              role: "assistant",
              content: assistantReply,
            },
          ],
        }));

        return;
      }

      const resolvedQuestion =
        typeof chatResult.resolved_message === "string" &&
        chatResult.resolved_message.trim()
          ? chatResult.resolved_message.trim()
          : cleanedQuestion;

      await runAlphaSQLSearch(
        resolvedQuestion,
        queryStartedAt,
        chatId,
        requestId
      );
    } catch (error) {
      updateChat(chatId, (chat) => ({
        ...chat,
        messages: [
          ...chat.messages.filter(
            (message) => !message.loading
          ),
          {
            type: "error",
            text: getDisplayText(
              error?.message,
              "Unable to process your message."
            ),
          },
        ],
      }));
    } finally {
      setIsSearching(false);
    }
  };


  const handleCandidateSelection = async (
    candidateRank
  ) => {
    if (
      !activeChat?.searchId ||
      isSelecting
    ) {
      return;
    }

    const chatId = activeChat.id;
    const activeSearchId = activeChat.searchId;

    setSelectingRank(candidateRank);

    try {
      const result = await selectCandidate(
        activeSearchId,
        candidateRank
      );

      setBackendStatus("connected");

      if (result.approved) {
        const finalAnswer = getDisplayText(
          result.message,
          `Candidate ${result.selected_rank} was approved.`
        );

        updateChat(chatId, (chat) => ({
          ...chat,
          messages: [
            ...chat.messages,
            {
              type: "assistant",
              text: finalAnswer,
              approvalLabel:
                `Candidate ${result.selected_rank} approved`,
              sql: result.final_sql,
              result: result.execution_result,
              executionError:
                result.execution_error,
            },
          ],
          contextHistory: [
            ...(chat.contextHistory || []),
            {
              role: "assistant",
              content: finalAnswer,
            },
          ],
          candidates: [],
          searchId: null,
        }));
      } else {
        const rejectionMessage = getDisplayText(
          result.message,
          "The candidates were rejected."
        );

        updateChat(chatId, (chat) => ({
          ...chat,
          messages: [
            ...chat.messages,
            {
              type: "assistant",
              text: rejectionMessage,
            },
          ],
          candidates: [],
          searchId: null,
        }));
      }
    } catch (error) {
      updateChat(chatId, (chat) => ({
        ...chat,
        messages: [
          ...chat.messages,
          {
            type: "error",
            text: getDisplayText(
              error?.message,
              "Candidate selection failed."
            ),
          },
        ],
      }));
    } finally {
      setSelectingRank(null);
    }
  };

  // Stable identity for the memoised candidate cards; it always calls the
  // latest handleCandidateSelection, so no state is read stale.
  const candidateSelectionRef = useRef(handleCandidateSelection);
  candidateSelectionRef.current = handleCandidateSelection;
  const onCandidateSelect = useCallback(
    (candidateRank) => candidateSelectionRef.current(candidateRank),
    []
  );


  const handleNewChat = () => {
    if (isSearching || isSelecting) {
      return;
    }

    if (
      activeChat &&
      activeChat.messages.length === 0 &&
      activeChat.candidates.length === 0
    ) {
      setQuestion("");
      return;
    }

    const newChat = createEmptyChat();

    setChats((currentChats) => [
      newChat,
      ...currentChats,
    ]);
    setActiveChatId(newChat.id);
    setQuestion("");
  };


  const handleChatSwitch = (chatId) => {
    if (
      isSearching ||
      isSelecting ||
      chatId === activeChatId
    ) {
      return;
    }

    setActiveChatId(chatId);
    setQuestion("");
  };


  const backendStatusLabel = {
    checking: "Checking backend",
    connected: "Backend connected",
    disconnected: "Backend unavailable",
  }[backendStatus];

  const workflowStage = isSelecting
    ? "Applying HITL decision"
    : isSearching
      ? "Agent processing"
      : candidates.length > 0
        ? "Awaiting HITL approval"
        : "Ready";

  const workflowTone = isSearching || isSelecting
    ? "active"
    : candidates.length > 0
      ? "warning"
      : "ready";


  return (
    <div className="industrial-shell">
      <aside className="industrial-sidebar">
        <div className="sidebar-brand">
          <h1>Industrial Intel</h1>
          <p>EPC Decision Support</p>
        </div>

        <button
          type="button"
          className="new-chat-button"
          onClick={handleNewChat}
          disabled={isSearching || isSelecting}
        >
          <span aria-hidden="true">＋</span>
          <span>New Chat</span>
        </button>

        <div className="sidebar-section chat-history-section">
          <div className="sidebar-section-title">
            Chat History
          </div>

          {visibleChats.length === 0 ? (
            <p className="sidebar-empty">
              Previous chats from this browser session will appear here.
            </p>
          ) : (
            <div className="history-list">
              {visibleChats.map((chat) => (
                <button
                  key={chat.id}
                  type="button"
                  className={`history-item ${
                    chat.id === activeChatId ? "active" : ""
                  }`}
                  title={chat.title}
                  onClick={() =>
                    handleChatSwitch(chat.id)
                  }
                  disabled={isSearching || isSelecting}
                >
                  <span className="history-icon">□</span>
                  <span>{chat.title}</span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="sidebar-footer">
          <div
            className={`system-status ${backendStatus}`}
            role="status"
          >
            <span className="status-dot" />
            <span>{backendStatusLabel}</span>
          </div>

          <div className="sidebar-profile">
            <div className="profile-mark">AI</div>
            <div>
              <strong>EPC Agent</strong>
              <span>Alpha-SQL + MCTS</span>
            </div>
          </div>
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div className="topbar-title">
            EPC Agentic AI Dashboard
          </div>

          <div className="topbar-actions">
            <button
              type="button"
              className="icon-button"
              onClick={handleNewChat}
              disabled={isSearching || isSelecting}
              title="Start a new chat"
              aria-label="Start a new chat"
            >
              ＋
            </button>

            <div
              className={`topbar-status ${backendStatus}`}
              title={backendStatusLabel}
            >
              <span className="status-dot" />
              API
            </div>

            <button
              type="button"
              className="primary-action"
              onClick={() =>
                handleSubmit({
                  preventDefault: () => {},
                })
              }
              disabled={
                isSearching ||
                isSelecting ||
                !question.trim()
              }
            >
              Run EPC Query
            </button>
          </div>
        </header>

        <main className="dashboard-grid">
          <section className="report-column">
            <div className="report-heading">
              <div>
                <span className="eyebrow">
                  LIVE AGENT WORKSPACE
                </span>
                <h2>EPC Database Assistant</h2>
                <p>
                  Natural-language project monitoring with
                  intent routing, Alpha-SQL, MCTS and human approval.
                </p>
              </div>

              <div className={`stage-chip ${workflowTone}`}>
                {workflowStage}
              </div>
            </div>

            <section
              className="conversation-canvas"
              aria-live="polite"
            >
              {messages.length === 0 && (
                <div className="welcome-task-card">
                  <div className="agent-avatar">AI</div>

                  <div className="task-card-body">
                    <div className="task-card-header">
                      <span className="agent-label">
                        EPC DECISION SUPPORT AGENT
                      </span>
                      <span className="task-time">
                        READY
                      </span>
                    </div>

                    <h3>
                      Ask about your EPC project database
                    </h3>

                    <p>
                      General messages receive a normal chat response.
                      Database questions are routed through Alpha-SQL and
                      MCTS, then the validated candidates are shown for
                      human approval.
                    </p>

                    <div className="capability-row">
                      <span>General chat</span>
                      <span>Database query</span>
                      <span>SQL validation</span>
                      <span>HITL approval</span>
                    </div>
                  </div>
                </div>
              )}

              {messages.map((message, index) => (
                <MessageCard
                  key={`${message.type}-${index}`}
                  message={message}
                  getDisplayText={getDisplayText}
                />
              ))}

              {candidates.length > 0 && (
                <section className="candidate-section">
                  <div className="candidate-section-header">
                    <div>
                      <span className="eyebrow">
                        HUMAN-IN-THE-LOOP REVIEW
                      </span>
                      <h3>Select the final candidate</h3>
                      <p>
                        Review the answer preview, reasoning path,
                        score and database result before approving.
                      </p>
                    </div>

                    {queryElapsedMs !== null && (
                      <div className="search-time-box">
                        <span>SEARCH TIME</span>
                        <strong>
                          {formatElapsedTime(queryElapsedMs)}
                        </strong>
                      </div>
                    )}
                  </div>

                  <div className="candidate-grid">
                    {candidates.map((candidate) => (
                      <CandidateCard
                        key={candidate.rank}
                        candidate={candidate}
                        disabled={
                          isSelecting || !searchId
                        }
                        selecting={
                          selectingRank === candidate.rank
                        }
                        onSelect={
                          onCandidateSelect
                        }
                      />
                    ))}
                  </div>

                  <button
                    type="button"
                    className="reject-button"
                    disabled={isSelecting || !searchId}
                    onClick={() =>
                      handleCandidateSelection(0)
                    }
                  >
                    {selectingRank === 0
                      ? "Rejecting..."
                      : "Reject all candidates"}
                  </button>
                </section>
              )}

              <div ref={chatEndRef} />
            </section>

            <form
              className="command-panel"
              onSubmit={handleSubmit}
            >
              <label htmlFor="epc-command">
                COMMAND AGENT
              </label>

              <div className="command-row">
                <textarea
                  ref={commandInputRef}
                  id="epc-command"
                  value={question}
                  onChange={(event) =>
                    setQuestion(event.target.value)
                  }
                  placeholder={
                    "Chat normally or ask a question about projects, vendors, materials, activities, expenses..."
                  }
                  disabled={
                    isSearching || isSelecting
                  }
                  rows={3}
                  aria-label="Chat message"
                  onKeyDown={(event) => {
                    if (
                      event.key === "Enter" &&
                      !event.shiftKey
                    ) {
                      event.preventDefault();
                      handleSubmit(event);
                    }
                  }}
                />

                <button
                  type="submit"
                  className="send-button"
                  disabled={
                    isSearching ||
                    isSelecting ||
                    !question.trim()
                  }
                  aria-label="Send message"
                >
                  {isSearching
                    ? "Working"
                    : isSelecting
                      ? "Wait"
                      : "Send"}
                  <span aria-hidden="true">→</span>
                </button>
              </div>

              <div className="command-hint">
                Enter to send · Shift + Enter for a new line
              </div>
            </form>
          </section>

          <aside className="context-panel">
            <section className="kpi-card dark-card">
              <div className="panel-title">
                Agent Status
              </div>

              <StatusMetric
                label="Backend"
                value={backendStatusLabel}
                tone={
                  backendStatus === "connected"
                    ? "teal"
                    : backendStatus === "checking"
                      ? "neutral"
                      : "danger"
                }
              />

              <StatusMetric
                label="Workflow Stage"
                value={workflowStage}
                tone={
                  workflowTone === "warning"
                    ? "orange"
                    : workflowTone === "active"
                      ? "teal"
                      : "neutral"
                }
              />

              <StatusMetric
                label="Validated Candidates"
                value={String(candidates.length)}
                tone={candidates.length > 0 ? "orange" : "neutral"}
              />

              <StatusMetric
                label="MCTS Rollouts"
                value={
                  rolloutsCompleted === null
                    ? "—"
                    : String(rolloutsCompleted)
                }
                tone={rolloutsCompleted ? "teal" : "neutral"}
              />
            </section>

            <section className="workflow-card">
              <div className="panel-title light-title">
                Agent Workflow
              </div>

              <WorkflowStep
                number="01"
                title="Intent Routing"
                text="Every message goes to /chat first."
                active={isSearching && candidates.length === 0}
              />

              <WorkflowStep
                number="02"
                title="Alpha-SQL + MCTS"
                text="Database questions generate and validate SQL candidates."
                active={isSearching}
              />

              <WorkflowStep
                number="03"
                title="Human Approval"
                text="Choose a validated candidate or reject them all."
                active={candidates.length > 0 || isSelecting}
              />

              <WorkflowStep
                number="04"
                title="Final Result"
                text="The approved query's execution result is shown in chat."
                active={false}
              />
            </section>

            <section className="query-summary-card">
              <div className="panel-title light-title">
                Current Query
              </div>

              <div className="summary-row">
                <span>Search time</span>
                <strong>
                  {queryElapsedMs === null
                    ? "—"
                    : formatElapsedTime(queryElapsedMs)}
                </strong>
              </div>

              <div className="summary-row">
                <span>Approval</span>
                <strong>
                  {candidates.length > 0
                    ? "Required"
                    : "—"}
                </strong>
              </div>

              <div className="summary-row">
                <span>Input locked</span>
                <strong>
                  {isSearching || isSelecting
                    ? "Yes"
                    : "No"}
                </strong>
              </div>

              <div className="industrial-note">
                Safety rule: the UI never auto-approves an
                Alpha-SQL candidate. Your existing HITL selection
                remains the final decision point.
              </div>
            </section>
          </aside>
        </main>
      </section>
    </div>
  );
}


const MessageCard = memo(function MessageCard({
  message,
  getDisplayText,
}) {
  const isUser = message.type === "user";
  const isError = message.type === "error";

  return (
    <div
      className={`message-row ${message.type}`}
    >
      {!isUser && (
        <div className={`agent-avatar ${isError ? "error-avatar" : ""}`}>
          {isError ? "!" : "AI"}
        </div>
      )}

      <div className="message-task-card">
        <div className="task-card-header">
          <span className="agent-label">
            {isUser
              ? "USER"
              : isError
                ? "SYSTEM ALERT"
                : "EPC AGENT"}
          </span>

          {message.loading && (
            <span className="working-label">
              PROCESSING
            </span>
          )}
        </div>

        <p>
          {getDisplayText(
            message.text,
            ""
          )}
        </p>

        {message.loading && (
          <div
            className="loading-dots"
            role="status"
            aria-label="Processing"
          >
            <span aria-hidden="true" />
            <span aria-hidden="true" />
            <span aria-hidden="true" />
          </div>
        )}

        {message.sql && (
          <div className="final-result">
            {message.approvalLabel && (
              <div className="approval-banner">
                ✓ {message.approvalLabel}
              </div>
            )}

            <h4>Execution result</h4>

            {message.executionError ? (
              <div className="error-box">
                {getDisplayText(
                  message.executionError,
                  "SQL execution failed."
                )}
              </div>
            ) : (
              <ResultTable
                result={message.result}
              />
            )}
          </div>
        )}
      </div>

      {isUser && (
        <div className="user-avatar">
          U
        </div>
      )}
    </div>
  );
});


function StatusMetric({
  label,
  value,
  tone = "neutral",
}) {
  return (
    <div className="status-metric">
      <div className="status-metric-row">
        <span>{label}</span>
        <strong>{value}</strong>
      </div>
      <div className="metric-track">
        <div className={`metric-fill ${tone}`} />
      </div>
    </div>
  );
}


function WorkflowStep({
  number,
  title,
  text,
  active,
}) {
  return (
    <div className={`workflow-step ${active ? "active" : ""}`}>
      <div className="workflow-number">
        {number}
      </div>

      <div>
        <strong>{title}</strong>
        <p>{text}</p>
      </div>
    </div>
  );
}


const CandidateCard = memo(function CandidateCard({
  candidate,
  disabled,
  selecting,
  onSelect,
}) {
  const reward = Number(
    candidate.reward ?? 0
  );

  const reasoningPath =
    Array.isArray(candidate.reasoning_path) &&
    candidate.reasoning_path.length > 0
      ? candidate.reasoning_path.join(" → ")
      : "Not available";

  const candidateFailed =
    candidate.validation_passed === false ||
    Boolean(candidate.execution_error) ||
    !candidate.sql ||
    !candidate.execution_result ||
    candidate.execution_result.success !== true ||
    candidate.execution_result.semantic_success === false ||
    candidate.execution_result.value_grounding_success === false;

  return (
    <article
      className={
        candidateFailed
          ? "candidate-card candidate-card-failed"
          : "candidate-card"
      }
    >
      <div className="candidate-top">
        <div>
          <span className="eyebrow">
            {candidateFailed
              ? "FAILED VALIDATION · CANNOT BE APPROVED"
              : "VALIDATED OPTION"}
          </span>
          <h4>
            Candidate {candidate.rank}
          </h4>
          <span className="occurrence-label">
            {candidate.occurrence_count ?? 1} occurrence(s)
          </span>
        </div>

        <span className="reward-badge">
          SCORE {reward.toFixed(3)}
        </span>
      </div>

      <div className="reasoning-panel">
        <span className="mini-label">
          REASONING PATH
        </span>
        <strong>{reasoningPath}</strong>
      </div>

      <div className="answer-preview">
        <span className="mini-label">
          ANSWER PREVIEW
        </span>

        <p>
          {candidate.answer_preview ||
            "No answer preview is available for this candidate."}
        </p>

        <span className="provisional-label">
          Provisional until approved
        </span>
      </div>

      <div className="candidate-data-block">
        <span className="mini-label">
          DATABASE RESULT
        </span>

        {candidate.execution_error ? (
          <div className="error-box">
            {typeof candidate.execution_error ===
            "string"
              ? candidate.execution_error
              : JSON.stringify(
                  candidate.execution_error
                )}
          </div>
        ) : (
          <ResultTable
            result={candidate.execution_result}
          />
        )}
      </div>

      <button
        type="button"
        className="approve-button"
        disabled={
          disabled || candidateFailed
        }
        onClick={() =>
          onSelect(candidate.rank)
        }
      >
        {candidateFailed
          ? "Candidate failed validation"
          : selecting
            ? "Approving..."
            : `Approve Candidate ${candidate.rank}`}
      </button>
    </article>
  );
});


// Rows drawn at a time. The full result stays in memory; only the DOM is
// limited, so a 6,890-row approved result does not draw 200k cells at once.
const RESULT_ROW_PAGE_SIZE = 100;


const ResultTable = memo(function ResultTable({ result }) {
  const [visibleRowCount, setVisibleRowCount] = useState(
    RESULT_ROW_PAGE_SIZE
  );

  const rows = Array.isArray(result)
    ? result
    : result?.rows;

  if (!Array.isArray(rows)) {
    return (
      <div className="empty-result">
        No execution result available.
      </div>
    );
  }

  if (rows.length === 0) {
    return (
      <div className="empty-result">
        No rows returned.
      </div>
    );
  }

  const firstRow = rows[0];
  const firstRowIsArray = Array.isArray(firstRow);

  if (
    !firstRowIsArray &&
    (!firstRow || typeof firstRow !== "object")
  ) {
    return (
      <div className="empty-result">
        Invalid result format.
      </div>
    );
  }

  const explicitColumns =
    !Array.isArray(result) &&
    Array.isArray(result?.columns) &&
    result.columns.length > 0
      ? result.columns
      : null;

  const columns = explicitColumns || (
    firstRowIsArray
      ? firstRow.map(
          (_, index) => `Column ${index + 1}`
        )
      : Object.keys(firstRow)
  );

  const reportedRowCount = Number(
    !Array.isArray(result)
      ? result?.row_count
      : rows.length
  );

  const totalRows = Number.isFinite(reportedRowCount)
    ? reportedRowCount
    : rows.length;

  const hiddenRowCount = Math.max(0, rows.length - visibleRowCount);

  const rowSummary = result?.has_more
    ? `Preview: ${rows.length} rows. Approve to display the full result.`
    : totalRows > rows.length
    ? `Showing ${rows.length} of ${totalRows} rows`
    : `${rows.length} ${rows.length === 1 ? "row" : "rows"}`;

  return (
    <div className="result-container">
      <div className="result-summary">
        {rowSummary}

        {Object.values(result?.column_units || {}).includes("unknown") && (
          <div>Percentage columns show raw database values; their units are unconfirmed.</div>
        )}
      </div>

      <div className="table-wrapper">
        <table>
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column}>
                  {column}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {rows.slice(0, visibleRowCount).map((row, rowIndex) => (
              <tr key={rowIndex}>
                {columns.map((column, columnIndex) => (
                  <td
                    key={`${rowIndex}-${column}`}
                  >
                    {formatTableValue(
                      Array.isArray(row)
                        ? row[columnIndex]
                        : row?.[column]
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {hiddenRowCount > 0 && (
        <div className="result-more">
          <span>
            Showing {visibleRowCount} of {rows.length} rows
          </span>
          <button
            type="button"
            onClick={() =>
              setVisibleRowCount(
                (count) => count + RESULT_ROW_PAGE_SIZE
              )
            }
          >
            Show {Math.min(RESULT_ROW_PAGE_SIZE, hiddenRowCount)} more
          </button>
          <button
            type="button"
            onClick={() => setVisibleRowCount(rows.length)}
          >
            Show all {rows.length}
          </button>
        </div>
      )}
    </div>
  );
});


function formatTableValue(value) {
  if (
    value === null ||
    value === undefined
  ) {
    return "NULL";
  }

  if (typeof value === "object") {
    return JSON.stringify(value);
  }

  return String(value);
}


export default App;
