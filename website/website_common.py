import streamlit as st
from haystack import Pipeline, component
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack_integrations.document_stores.mongodb_atlas import MongoDBAtlasDocumentStore
from haystack.utils import Secret
from haystack.components.builders import ChatPromptBuilder, PromptBuilder
from haystack.dataclasses import ChatMessage
from haystack.tools.tool import Tool
from haystack_experimental.chat_message_stores.in_memory import InMemoryChatMessageStore
from haystack_experimental.components.retrievers import ChatMessageRetriever
from haystack_experimental.components.writers import ChatMessageWriter
from haystack.components.joiners import ListJoiner
from haystack_integrations.components.retrievers.mongodb_atlas import MongoDBAtlasEmbeddingRetriever
from haystack.components.generators import OpenAIGenerator
from pymongo import MongoClient
from typing import List, Dict, Annotated, Literal
from functools import partial
import re
import json
import os
import dotenv
from template import METADATA_FILTER_TEMPLATE

dotenv.load_dotenv()

class ParaphraserPipeline:
    def __init__(self, chat_message_store):
        self.memory_retriever = ChatMessageRetriever(chat_message_store)
        self.pipeline = Pipeline()
        self.pipeline.add_component("prompt_builder", ChatPromptBuilder(variables=["query","memories"], required_variables=["query", "memories"]))
        self.pipeline.add_component("generator", OpenAIChatGenerator(model="gpt-5-mini-2025-08-07", api_key=Secret.from_token(os.environ["OPENAI_API_KEY"])))
        self.pipeline.add_component("memory_retriever", self.memory_retriever)

        self.pipeline.connect("prompt_builder.prompt", "generator.messages")
        self.pipeline.connect("memory_retriever", "prompt_builder.memories")
    
    def run(self, query):
        messages = [
            ChatMessage.from_system(
                "You are a helpful assistant that paraphrases user queries based on previous conversations."
            ),
            ChatMessage.from_user(
                """
                Please paraphrase the following query based on the conversation history provided below. If the conversation history is empty, please return the query as is.
                history:
                {% for memory in memories %}
                    {{memory.text}}
                {% endfor %}
                query: {{query}}
                answer:
                """
            )
        ]

        res = self.pipeline.run(
            data = {
                "prompt_builder":{
                    "query": query,
                    "template": messages
                }
            },
            include_outputs_from=["generator"]
        )
        return res["generator"]["replies"][0].text
    
class ChatHistoryPipeline:
    def __init__(self, chat_message_store):
        self.chat_message_store = chat_message_store
        self.pipeline = Pipeline()
        self.pipeline.add_component("memory_retriever", ChatMessageRetriever(chat_message_store))
        self.pipeline.add_component("prompt_builder", PromptBuilder(variables=["memories"], required_variables=["memories"], template="""
        Previous Conversations history:
        {% for memory in memories %}
            {{memory.text}}
        {% endfor %}
        """))
        self.pipeline.connect("memory_retriever", "prompt_builder.memories")

    def run(self):
        res = self.pipeline.run(
            data = {},
            include_outputs_from=["prompt_builder"]
        )
        return res["prompt_builder"]["prompt"]

class MongoDBAtlas:
    def __init__(self, mongo_connection_string: str):
        self.client = MongoClient(mongo_connection_string)
        self.db = self.client.depato_store
        self.material_collection = self.db.materials
        self.category_collection = self.db.categories
        self.common_info_collection = self.db.common_info

    def get_materials(self):
        return [doc['name'] for doc in self.material_collection.find()]

    def get_categories(self):
        return [doc['name'] for doc in self.category_collection.find()]
    
    def get_common_info(self) -> List[Dict]:
        return list(self.common_info_collection.find({}, {"_id": 0}))
    
@component
class GetMaterials:
    def __init__(self):
        self.db = MongoDBAtlas(os.environ['MONGO_CONNECTION_STRING'])
    
    @component.output_types(materials=List[str])
    def run(self):
        materials = self.db.get_materials()
        return {"materials": materials}
    
@component
class GetCategories:
    def __init__(self):
        self.db = MongoDBAtlas(os.environ['MONGO_CONNECTION_STRING'])
    
    @component.output_types(categories=List[str])
    def run(self):
        categories = self.db.get_categories()
        return {"categories": categories}
    
@component
class GetCommonInfo:
    def __init__(self):
        self.db = MongoDBAtlas(os.environ['MONGO_CONNECTION_STRING'])
    
    @component.output_types(common_info=List[Dict])
    def run(self):
        common_info = self.db.get_common_info()
        return {"common_info": common_info}

class RetrieveAndGenerateAnswerPipeline:
    def __init__(self, chat_message_store, document_store):
        self.chat_message_store = chat_message_store
        self.document_store = document_store
        self.pipeline = Pipeline()
        self.pipeline.add_component("embedder", SentenceTransformersTextEmbedder())
        self.pipeline.add_component("retriever", MongoDBAtlasEmbeddingRetriever(document_store=document_store, top_k=10))
        self.pipeline.add_component("prompt_builder", ChatPromptBuilder(variables=["query","documents"], required_variables=["query", "documents"]))
        self.pipeline.add_component("generator", OpenAIChatGenerator(model="gpt-5-mini-2025-08-07", api_key=Secret.from_token(os.environ["OPENAI_API_KEY"])))
        
        self.pipeline.connect("embedder", "retriever")
        self.pipeline.connect("retriever", "prompt_builder.documents")
        self.pipeline.connect("prompt_builder.prompt", "generator.messages")

    def run(self, query: str, filter: dict = {}):
        messages = [
            ChatMessage.from_system(
                "You are a helpful shop assistant that will give products recommendation based on user query and metadata filtering. "
            ),
            ChatMessage.from_user(
                """
                You are a shop assistant that helps users find the best products in a shopping mall.
                You will be given a query and a list of products. Your task is to generate a response.

                The output rules:
                1. If products are relevant:
                - Start with a short summary of the query.
                - Then list products in this format:

                    <index>. <product_name>  
                    Price: <product_price>  
                    Material: <product_material>  
                    Category: <product_category>  
                    Brand: <product_brand>  
                    Recommendation: <product_recommendation>  

                Notes:
                - <product_name> → from product.meta.title  
                - <product_price> → from product.meta.price  
                - <product_material> → from product.meta.material  
                - <product_category> → from product.meta.category  
                - <product_brand> → from product.meta.brand  
                - <product_recommendation> → explain why it's a good choice, based on product.content  

                2. If no products are relevant OR the query is about general information 
                (store location, contact, return policy, shipping, etc.):  
                - Skip the product list entirely.

                3. Always include a final section called **"Common Information"**.  
                This should summarize general store details such as:  
                - Store name  
                - Contact info (email, phone, WhatsApp if available)  
                - Store hours or location  
                - Return policy  
                - Shipping information  

                ---

                    The query is: {{query}}
                    The products are:
                    {% for product in documents %}
                    ===========================================================
                    {{loop.index}}. product_name: {{ product.meta.title }}
                    product_price: {{ product.meta.price }}
                    product_material: {{ product.meta.material }}
                    product_category: {{ product.meta.category }}
                    product_brand: {{ product.meta.brand }}
                    product_content: {{ product.content }}
                    {% endfor %}
                    ===========================================================

                    Answer:
                    """
            )
        ]
        res = self.pipeline.run(
            data={
                "embedder":{
                    "text": query,
                },
                "retriever":{
                    "filters": filter
                },
               "prompt_builder":{
                   "query": query,
                   "template": messages
               }
            },
            include_outputs_from=["generator"]
        )
        return res["generator"]["replies"][0].text
    
class MetaDataFilterPipeline:
    def __init__(self, get_materials, get_categories, template):
        self.get_materials = get_materials
        self.get_categories = get_categories
        self.template = template

        self.pipeline = Pipeline()
        self.pipeline.add_component("materials", GetMaterials())
        self.pipeline.add_component("categories", GetCategories())
        self.pipeline.add_component(
            "prompt_builder",
            PromptBuilder(
                template=self.template,
                required_variables=["input", "materials", "categories"],
            )
        )
        self.pipeline.add_component("generator", OpenAIGenerator(
            model="gpt-5-mini-2025-08-07",
            api_key=Secret.from_token(os.environ['OPENAI_API_KEY'])
        ))
        self.pipeline.connect("materials.materials", "prompt_builder.materials")
        self.pipeline.connect("categories.categories", "prompt_builder.categories")
        self.pipeline.connect("prompt_builder","generator")

    def run(self, query: str):
        res = self.pipeline.run(
            data={
                "prompt_builder": {
                    "input": query,
                },
            },
        )
        return res["generator"]["replies"][0]

class CommonInformationPipeline:
    def __init__(self, chat_message_store, document_store):
        self.chat_message_store = chat_message_store
        self.document_store = document_store
        self.pipeline = Pipeline()
        self.pipeline.add_component("embedder", SentenceTransformersTextEmbedder())
        self.pipeline.add_component(
            "retriever",
            MongoDBAtlasEmbeddingRetriever(
                document_store=document_store,
                top_k=5
            )
        )
        self.pipeline.add_component(
            "prompt_builder",
            ChatPromptBuilder(
                variables=["query", "documents"],
                required_variables=["query", "documents"]
            )
        )
        self.pipeline.add_component(
            "generator",
            OpenAIChatGenerator(
                model="gpt-5-mini-2025-08-07",
                api_key=Secret.from_token(os.environ["OPENAI_API_KEY"])
            )
        )

        self.pipeline.connect("embedder", "retriever")
        self.pipeline.connect("retriever", "prompt_builder.documents")
        self.pipeline.connect("prompt_builder.prompt", "generator.messages")

    def run(self, query: str, filter: dict = {}):
        messages = [
            ChatMessage.from_system(
                "You are a helpful assistant that provides company policy, return, and shipping information."
            ),
            ChatMessage.from_user(
                """
                The user is asking for general information (not product recommendation).
                Please answer clearly and concisely using the following documents if available.

                Query: {{query}}
                {% if documents|length > 0 %}
                Retrieved info:
                {% for doc in documents %}
                {{ loop.index }}. {{ doc.content }}
                {% endfor %}
                {% else %}
                No related document found.
                {% endif %}

                Answer:
                """
            )
        ]

        res = self.pipeline.run(
            data={
                "embedder": {"text": query},
                "retriever": {"filters": filter},
                "prompt_builder": {"query": query, "template": messages}
            },
            include_outputs_from=["generator"]
        )
        return res["generator"]["replies"][0].text

def retrieve_and_generate(query: Annotated[str, "User query"]):
    """
    This tool retrieves products based on user query and generates an answer.
    """
    paraphrased = st.session_state.paraphraser_pipeline.run(query)
    if isinstance(paraphrased, dict):
        if "output" in paraphrased:
            paraphrased_query = paraphrased["output"]
        elif "replies" in paraphrased:
            paraphrased_query = paraphrased["replies"][0].text
        else:
            paraphrased_query = str(paraphrased)
    else:
        paraphrased_query = str(paraphrased)
        
    result = st.session_state.metadata_filter_pipeline.run(paraphrased_query)
    
    if isinstance(result, dict):
        text_result = result.get("output", "")
    else:
        text_result = str(result)
        
    data = {}
    try:
        json_match = re.search(r'```json\n(.*?)\n```', text_result, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(1))
    except Exception:
        data = {}

    return st.session_state.retrieve_and_generate_pipeline.run(paraphrased_query, data)

def retrieve_common_information(query: Annotated[str, "User query"]):
    """
    This tool retrieves common information (policies, return, shipping, etc.)
    """
    return st.session_state.common_information_pipeline.run(query)

def response_handler(query):
    """
    Handles the user's query and generates a response using the Agent.
    It also manages the chat history.
    """
    messages_history = st.session_state.chat_message_store.messages
    messages_history.append(ChatMessage.from_user(query))
    
    response = st.session_state.agent.run(messages=messages_history)
    response_text = response["messages"][-1].text
    
    st.session_state.chat_message_writer.run([
        ChatMessage.from_user(query),
        ChatMessage.from_assistant(response_text)
    ])
    return response_text

if __name__ == "__main__":

    if 'chat_message_store' not in st.session_state:
        st.session_state.chat_message_store = InMemoryChatMessageStore()
    
    if 'document_store' not in st.session_state:
        st.session_state.document_store = MongoDBAtlasDocumentStore(
            database_name="depato_store",
            collection_name="products",
            vector_search_index="vector_index",
            full_text_search_index="search_index",
        )
        
    if 'common_info_document_store' not in st.session_state:
        st.session_state.common_info_document_store = MongoDBAtlasDocumentStore(
            database_name="depato_store",
            collection_name="common_information",
            vector_search_index="vector_index",
            full_text_search_index="search_index",
        )
    
    if 'paraphraser_pipeline' not in st.session_state:
        st.session_state.paraphraser_pipeline = ParaphraserPipeline(chat_message_store=st.session_state.chat_message_store)

    if 'chat_history_pipeline' not in st.session_state:
        st.session_state.chat_history_pipeline = ChatHistoryPipeline(chat_message_store=st.session_state.chat_message_store)

    if 'retrieve_and_generate_pipeline' not in st.session_state:
        st.session_state.retrieve_and_generate_pipeline = RetrieveAndGenerateAnswerPipeline(chat_message_store=st.session_state.chat_message_store, document_store=st.session_state.document_store)

    if 'metadata_filter_pipeline' not in st.session_state:
        st.session_state.metadata_filter_pipeline = MetaDataFilterPipeline(
            get_materials=GetMaterials(),
            get_categories=GetCategories(),
            template=METADATA_FILTER_TEMPLATE
        )

    if "common_information_pipeline" not in st.session_state:
        st.session_state.common_information_pipeline = CommonInformationPipeline(
            chat_message_store=st.session_state.chat_message_store,
            document_store=st.session_state.common_info_document_store
        )

    if 'chat_message_writer' not in st.session_state:
        st.session_state.chat_message_writer = ChatMessageWriter(st.session_state.chat_message_store)


    if 'retrieve_and_generate_tool' not in st.session_state:
        st.session_state.retrieve_and_generate_tool = Tool(
            name="retrieve_and_generate_recommendation",
            description="Use this tool to create metadata filter, retrieve products based on user query, and generate an answer.",
            function=retrieve_and_generate,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user query to retrieve products and generate an answer."
                    }
                },
                "required": ["query"]
            }
        )

    if "common_information_tool" not in st.session_state:
        st.session_state.common_information_tool = Tool(
            name="retrieve_common_information",
            description="Use this tool to answer general questions about policies, return, and shipping.",
            function=retrieve_common_information,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user query for general information (return, shipping, etc)."
                    }
                },
                "required": ["query"]
            }
        )


    if "agent" not in st.session_state:
        st.session_state.agent = Agent(
            chat_generator=OpenAIChatGenerator(
                model="gpt-5-mini-2025-08-07",
                api_key=Secret.from_token(os.environ["OPENAI_API_KEY"])
            ),
            tools=[
                st.session_state.retrieve_and_generate_tool,
                st.session_state.common_information_tool
            ],
            system_prompt="""
            You are a helpful shop assistant. 
            DECISION LOGIC:
            1. If the user asks about products, use the `retrieve_and_generate_recommendation` tool.
            2. If the user asks about common information (policies, return, shipping), use the `retrieve_common_information` tool.
            3. If it's just greetings or casual chat, respond directly without using tools.

            Each time you receive the result of a tool call, ask yourself: "Am I done with the task?". 
            If yes, respond with the final result. If no, continue with the next tool call.
            """,
            exit_conditions=["text"],
            max_agent_steps=20,
        )
        st.session_state.agent.warm_up()


    for message in st.session_state.chat_message_store.messages:
        with st.chat_message(message.role.value):
            st.markdown(message.text)


    if prompt := st.chat_input("Hello, what can I help you today?"):
        with st.chat_message("user"):
            st.markdown(prompt)

        response = response_handler(prompt)
        with st.chat_message("assistant"):
            st.markdown(response)