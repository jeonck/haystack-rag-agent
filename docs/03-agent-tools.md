# What tools does the agent have?

The agent in this app is a Haystack `Agent` component. It runs a loop:
the chat generator decides what to do next, calls a tool if needed, reads
the tool's result, and repeats until it can answer or hits the step limit
(10 steps here).

It has two tools, defined in `app/agent.py`:

1. `search_documents` — runs the retrieval pipeline for a query and
   returns the top passages with their `[source: ...]` citations. This is
   the tool the agent is supposed to use before answering any question
   about the app. The retrieval pipeline is the same one the `/api/query`
   endpoint uses, so the agent and the plain RAG endpoint never disagree
   about what the documents say.

2. `calculator` — evaluates a simple arithmetic expression safely (only
   numbers and `+ - * / **` are allowed). It exists so the agent does not
   have to do arithmetic in its head, and so the example shows a tool
   that is not a retrieval call.

A tool in Haystack is a `Tool` object with a name, a description the model
reads to decide when to call it, a JSON schema for its parameters, and a
plain Python function that does the work. The agent's system prompt tells
it to search first, cite sources, and say when the documents contain no
evidence instead of guessing.

The agent needs a language model: it only runs when `LLM_BASE_URL` points
at a running OpenAI-compatible server. Without one, `/api/agent` returns
an error explaining that, and the CLI refuses with the same message.
