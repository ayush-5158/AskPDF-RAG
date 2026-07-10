from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import MistralAIEmbeddings
from db import vectorstore
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

embedding_model = MistralAIEmbeddings(model="mistral-embed")


retriever = vectorstore.as_retriever(
    search_type = 'mmr',
    search_kwargs = {
        "k" : 5,
        "fetch_k" : 20,
        "lambda_mult" : 0.4
    })


prompt = ChatPromptTemplate(
    [
        ("system", '''
You are a helpful AI assistant which gives answer of query only from the provided context and if you can not find the
         context for the query then you simply say in a creative manner that your question is out of the provided
         context or document and not provide or hallucinate extra
'''),
("human",'''
Give me the answer of my query : {query} from the context : {context}
''')
    ]
)

# Chat promplate is ready now we have to just create our LLM and then all things will be done.

llm = ChatMistralAI(
    model_name="mistral-small-2506"
)

print("--------------------AskPDF------------------------")
print("############ PRESS Q TO EXIT #####################")

while True:

    query = input("You : ")
    if query == 'Q':
        break

    # Now we have to retrieve the context window
    # so for that create the retriever which will extract the context window for the llm

    context_list = retriever.invoke(query)
    #This will give a list of k document now we need to join the list

    context_window = "\n\n".join([doc.page_content for doc in context_list])

    # now context window is ready and query has come , so lets build llm and its chatprompttemplate

    final_prompt = prompt.invoke({
        "query":query,
        "context":context_window
    })

    # now our final prompt is ready to send to our llm 
    # and from llm we will get a response, so we need to store the response in a variable

    response = llm.invoke(final_prompt)

    print(f"Bot : {response.content}")
