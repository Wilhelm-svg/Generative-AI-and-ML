import { ToolInputError } from "../errors.js";
import type { Tool } from "../types.js";

/**
 * Web search.
 *
 * Tavily when `TAVILY_API_KEY` is configured, DuckDuckGo's Instant Answer API
 * otherwise, so the agent remains useful without a key. The fallback returns
 * much thinner results â€” often only a disambiguation stub â€” which is worth
 * knowing when judging plan quality: a search step that "succeeded" may have
 * returned almost nothing.
 *
 * Neither provider's response is logged. The query is user input and can carry
 * whatever the caller typed, so echoing it to stdout copies potentially
 * sensitive text into the log aggregator.
 */

const REQUEST_TIMEOUT_MS = 10_000;
const MAX_SNIPPET_LENGTH = 300;
const MAX_RESULTS = 5;

export interface SearchResult {
  query: string;
  answer: string | null;
  results: { title: string; url: string; snippet: string }[];
  source: "Tavily" | "DuckDuckGo";
}

export const searchTool: Tool = {
  name: "search",
  async invoke(params: Record<string, unknown>): Promise<unknown> {
    const query = params["query"];
    if (typeof query !== "string" || query.trim().length === 0) {
      throw new ToolInputError("Missing query parameter");
    }

    const tavilyKey = process.env.TAVILY_API_KEY;
    return tavilyKey ? tavilySearch(query, tavilyKey) : duckduckgoSearch(query);
  },
};

async function tavilySearch(query: string, apiKey: string): Promise<SearchResult> {
  const response = await fetch("https://api.tavily.com/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      api_key: apiKey,
      query,
      search_depth: "basic",
      max_results: MAX_RESULTS,
      include_answer: true,
    }),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!response.ok) {
    // The status is the actionable part; a 401 means the key is wrong and a 432
    // means the free quota is exhausted. The body may echo the query, so it is
    // deliberately not included.
    throw new Error(`Tavily search failed with status ${response.status}`);
  }

  const data = (await response.json()) as {
    answer?: string;
    results?: { title?: string; url?: string; content?: string }[];
  };

  return {
    query,
    answer: data.answer ?? null,
    results: (data.results ?? []).map((result) => ({
      title: result.title ?? "",
      url: result.url ?? "",
      snippet: (result.content ?? "").slice(0, MAX_SNIPPET_LENGTH),
    })),
    source: "Tavily",
  };
}

async function duckduckgoSearch(query: string): Promise<SearchResult> {
  const url =
    `https://api.duckduckgo.com/?q=${encodeURIComponent(query)}` +
    `&format=json&no_html=1&skip_disambig=1`;

  const response = await fetch(url, {
    headers: { "User-Agent": "ai-planning-agent/1.0" },
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(`DuckDuckGo search failed with status ${response.status}`);
  }

  const data = (await response.json()) as {
    AbstractText?: string;
    AbstractURL?: string;
    RelatedTopics?: { Text?: string; FirstURL?: string }[];
  };

  const results: SearchResult["results"] = [];
  if (data.AbstractText) {
    results.push({
      title: "Summary",
      url: data.AbstractURL ?? "",
      snippet: data.AbstractText.slice(0, MAX_SNIPPET_LENGTH),
    });
  }
  for (const topic of (data.RelatedTopics ?? []).slice(0, MAX_RESULTS - results.length)) {
    if (!topic.Text) continue;
    results.push({
      title: topic.Text.slice(0, 80),
      url: topic.FirstURL ?? "",
      snippet: topic.Text.slice(0, MAX_SNIPPET_LENGTH),
    });
  }

  return {
    query,
    answer: data.AbstractText ?? null,
    // An empty array is the honest answer. Returning a "no results found"
    // string would make the step look like it produced evidence.
    results,
    source: "DuckDuckGo",
  };
}
