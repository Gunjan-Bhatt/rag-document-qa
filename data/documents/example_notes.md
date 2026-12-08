# Example Project Notes

A Retrieval-Augmented Generation system answers questions by retrieving relevant passages from a collection of documents and using those passages as context for an answer.

A typical pipeline includes document loading, text cleaning, chunking, embedding generation, vector indexing, semantic retrieval, and answer synthesis.

Chunk overlap helps preserve context near boundaries between adjacent text chunks. The retriever should return relevant source passages so that generated answers can be checked against evidence.

For a trustworthy document question answering system, the assistant should say when the supplied documents do not contain enough information instead of inventing an answer.
