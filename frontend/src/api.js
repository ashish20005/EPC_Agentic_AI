import axios from "axios";

const configuredBaseUrl =
  import.meta.env.VITE_API_BASE_URL?.trim();

const browserHostname =
  typeof window !== "undefined" && window.location.hostname
    ? window.location.hostname
    : "127.0.0.1";

// The FastAPI backend runs on 8000 (README). 8001 is the local LLM server
// (app/config.py LLM_BASE_URL), not this API. Override with VITE_API_BASE_URL.
export const API_BASE_URL =
  configuredBaseUrl || `http://${browserHostname}:8000`;

const commonHeaders = {
  "Content-Type": "application/json",
};

const healthClient = axios.create({
  baseURL: API_BASE_URL,
  headers: commonHeaders,
  timeout: 5000,
});

// Chat should be responsive, but local model responses
// can sometimes take longer than 30 seconds.
const chatClient = axios.create({
  baseURL: API_BASE_URL,
  headers: commonHeaders,
  timeout: 120000,
});

// Alpha-SQL must finish inside the required five-minute
// application target. Keep this at five minutes so a
// genuine performance regression remains visible.
const alphaSqlClient = axios.create({
  baseURL: API_BASE_URL,
  headers: commonHeaders,
  timeout: 300000,
});

function getErrorMessage(
  error,
  fallbackMessage
) {
  const responseData =
    error.response?.data;

  if (
    typeof responseData === "string"
  ) {
    return responseData;
  }

  if (
    typeof responseData?.detail ===
    "string"
  ) {
    return responseData.detail;
  }

  if (
    typeof responseData?.message ===
    "string"
  ) {
    return responseData.message;
  }

  if (
    Array.isArray(
      responseData?.detail
    )
  ) {
    return responseData.detail
      .map(
        (item) =>
          item.msg ||
          JSON.stringify(item)
      )
      .join(", ");
  }

  if (
    error.code === "ECONNABORTED" ||
    error.code === "ETIMEDOUT"
  ) {
    return fallbackMessage;
  }

  if (!error.response && error.request) {
    return (
      "Cannot connect to the EPC backend. " +
      `Expected API at ${API_BASE_URL}.`
    );
  }

  if (
    typeof error.message === "string"
  ) {
    return error.message;
  }

  return fallbackMessage;
}

function ensureObjectResponse(
  data,
  endpointName
) {
  if (
    data === null ||
    typeof data !== "object" ||
    Array.isArray(data)
  ) {
    throw new Error(
      `${endpointName} returned an invalid response format.`
    );
  }

  return data;
}

export async function checkBackendHealth() {
  try {
    await healthClient.get("/health");
    return true;
  } catch {
    return false;
  }
}

export async function routeChatMessage(
  message,
  history = [],
  requestId
) {
  try {
    const safeHistory = Array.isArray(history)
      ? history
          .filter(
            (item) =>
              item &&
              (
                item.role === "user" ||
                item.role === "assistant"
              ) &&
              typeof item.content === "string" &&
              item.content.trim()
          )
          .slice(-12)
          .map((item) => ({
            role: item.role,
            content: item.content.trim(),
          }))
      : [];

    const response =
      await chatClient.post(
        "/chat",
        {
          message,
          history: safeHistory,
        },
        { headers: { "X-Request-ID": requestId } }
      );

    return ensureObjectResponse(
      response.data,
      "/chat"
    );
  } catch (error) {
    throw new Error(
      getErrorMessage(
        error,
        "General chat took too long or the local model is unavailable."
      ),
      { cause: error }
    );
  }
}

export async function searchAlphaSQL(
  question,
  requestId
) {
  try {
    const response =
      await alphaSqlClient.post(
        "/alpha-sql/search",
        {
          question,
        },
        { headers: { "X-Request-ID": requestId } }
      );

    const data =
      ensureObjectResponse(
        response.data,
        "/alpha-sql/search"
      );

    if (!Array.isArray(data.candidates)) {
      data.candidates = [];
    }

    return data;
  } catch (error) {
    throw new Error(
      getErrorMessage(
        error,
        "Alpha-SQL did not finish within five minutes."
      ),
      { cause: error }
    );
  }
}

export async function selectCandidate(
  searchId,
  candidateRank
) {
  try {
    const response =
      await alphaSqlClient.post(
        "/alpha-sql/select",
        {
          search_id: searchId,
          candidate_rank:
            candidateRank,
        },
        { headers: { "X-Request-ID": searchId } }
      );

    return ensureObjectResponse(
      response.data,
      "/alpha-sql/select"
    );
  } catch (error) {
    throw new Error(
      getErrorMessage(
        error,
        "Candidate selection failed."
      ),
      { cause: error }
    );
  }
}