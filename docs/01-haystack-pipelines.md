# What is a Haystack pipeline?

A Haystack pipeline is a directed graph of components that turns a request
into an answer. You build it with the `Pipeline` class, add components with
`add_component`, and wire their inputs and outputs together with `connect`.

Each component does one job and declares typed input and output sockets.
For example, a retriever takes a `query` string and outputs `documents`;
a prompt builder takes `documents` and a `query` and outputs a `prompt`;
a chat generator takes a `prompt` and outputs `replies`.

A typical retrieval-augmented generation (RAG) query pipeline looks like
this: a query embedder turns the question into a vector, a retriever finds
the most relevant documents in a document store, a prompt builder puts the
question and the documents into a prompt template, and a chat generator
asks a language model to answer from that context.

An indexing pipeline is the other half: converters turn files into
documents, a cleaner normalises the text, a splitter cuts it into chunks,
embedders attach vectors, and a document writer stores the chunks in a
document store.

Pipelines are serialisable: `pipeline.dumps()` writes the whole graph to
YAML, and `Pipeline.loads()` rebuilds it. That makes a pipeline a versioned
artifact, not just code that runs once.

This app's pipelines live in `app/pipelines.py`. The indexing pipeline is
`build_indexing_pipeline`, retrieval is `build_retrieval_pipeline`, and the
full question-answering pipeline is `build_query_pipeline`.
