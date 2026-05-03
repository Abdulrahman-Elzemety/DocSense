DocSense - Generic Q/A System on any Document Base
Tools used: LangChain, LLM, Vector Database, Embedding Model
• Generic Admin UI allowing the user to point to the document base.
• UI to allow the admin to check the vector database content and manage it.
• App UI to allow users to ask questions and the system will answer and provide the source for the answer from the document base. 

Technology Details Description
I want to use the following technologies:
LLM : openAI models
Embedding Model : openAI
Vector Database : Facebook
LangChain : latest version, to abstract all interactions with the LLM model

I want you to create a virtual environment for python inside the project so we dont conflict with any other projects.
I want you to create a .env file where we provide the open ai key and the LLM model name, this way we can easily change from one provider to another and from one model to another using the LangChaon abstraction.

The index with the embeding and chunks should be saved after the first time the doc is inserted so on next runs we dont have to redo the indexing or the embedding conversion.

Frontend: 
I want to have an entry point for administration, so the admin can use it to select the documents that will be indexed and splitted into chunks of 1000 characters with an overlap of 200 characters, depending on if the chunking  approach needs theese limits or not. The admin should also be able to select the chunk size and the overlap size and the chunking technique. The admin should be able to point to a folder where the documents are located, or to a list of files. After the documents are indexed, the admin should be able to see the content of the vector database, including the chunks and their corresponding documents. They should have the ability to add, edit, and delete documents and chunks, as well as edit the chunk size and overlap size and chunking technique, this is to ensure the admin will have full control over the vector database.


Frontend UI: 
I want a simple and clean interface, where the user can ask a question and get an answer from the document base. The answer should be displayed along with the source from which it was extracted, along with a confidence score, if the technology allows.

Do not use emojis in the ui and use png or svg icons.

I'm thinking of using python for the backend and streamlit for the frontend. 
