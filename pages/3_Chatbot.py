import streamlit as st
from datetime import datetime
import pydantic
from beaver import BeaverDB
from fastembed import TextEmbedding
import argo
from argo import Message
from argo.client import stream
from argo.skills import chat
import os
from typing import List
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file


# --- Configuration ---
DB_PATH = "knowledge_base.db"
COLLECTION_NAME = "documents"

# --- Helper Functions (cached for performance) ---


@st.cache_resource
def get_db():
    """Initializes and returns the BeaverDB instance."""
    if not os.path.exists(DB_PATH):
        return None
    return BeaverDB(DB_PATH)


@st.cache_resource
def get_embedding_model():
    """Loads and caches the fastembed model."""
    return TextEmbedding(model_name="BAAI/bge-small-en-v1.5")


def search_knowledge_base(query: str) -> List[str]:
    """
    Searches the BeaverDB collection for the top 3 most relevant document chunks.
    """
    db = get_db()
    embedding_model = get_embedding_model()
    if not db or not embedding_model:
        return []

    query_embedding = list(embedding_model.embed(query))[0]
    docs_collection = db.collection(COLLECTION_NAME)

    search_results = docs_collection.search(vector=query_embedding.tolist(), top_k=5)

    return [doc for doc, distance in search_results]


class Summary(pydantic.BaseModel):
    summary: str
    relevant: bool

class Event(pydantic.BaseModel):
    title: str
    date: datetime
    description: str


class Calendar:
    def __init__(self, *events):
        self.events = list(events)


class ModeloEspecie(pydantic.BaseModel):
    nombre_estudiante:str
    tipo_especie:str
    carrera:str
    
class EspecieManager:
     def __init__(self):
        self.especie_events = []

    
ESPECIES_PERMITIDAS = ["Justificación de faltas", "asentamiento de notas", "solicitud de beca", "cambio de programación", "cambio de carrera","especie valorada"]

# O si prefieres en mayúsculas para consistencia
ESPECIES_PERMITIDAS = [esp.lower() for esp in ESPECIES_PERMITIDAS]

@st.cache_resource
def initialize_agent():
    """
    Initializes and configures the ARGO ChatAgent with RAG skills.
    """
    # Make sure you have your LLM provider's API key in an .env file
    if not os.getenv("TOKEN"):
        st.error("TOKEN environment variable not set. Please create a .env file.")
        return None

    llm = argo.LLM(
        model="google/gemini-2.5-flash",
        api_key=os.getenv("TOKEN"),
        base_url="https://openrouter.ai/api/v1",
        verbose=True,
    )

    agent = argo.ChatAgent(
        name="BoliBot",
        description="Presentate como ayuda para dudas sobre el sistema academico.",
        llm=llm,
        skills=[chat],  # Pre-built casual chat skill
    )

    agent.calendar = Calendar(
        Event(title="Aniversario Itb", date=datetime(2025, 11, 19, 15, 0), description="Discuss project updates."),
        Event(title="Integracion de Itb", date=datetime(2025, 10, 10, 10, 30), description="Mañana deportiva"),
        Event(title="Campeonato Relampago", date=datetime(2025, 9, 19, 10, 30), description="Campeonato Relampago Administrativo"),
        Event(title="Festividad de Navidad", date=datetime(2025, 12, 6, 8, 30), description="Fiesta de Navidad interinstitucion de ITB y UBE")
    )

    agent.especie_manager = EspecieManager()



    @agent.skill
    async def handle_calendar(ctx: argo.Context):
        """
        Handles calendar-related queries.
        Use this for general questions about dates, days of the week, months, etc.
        The schedule of user events, add new events, and list existing events.
        """

        ctx.add(Message.system(f"Today is: {datetime.now().strftime('%Y-%m-%d')}"))

        tool = await ctx.equip(tools=[list_calendar, add_event])
        result = await ctx.invoke(tool)

        ctx.add(Message.system(result))

        await ctx.reply()

    @agent.tool
    async def add_event(title: str, date: datetime, description: str):
        """
        Adds a new event to the user calendar.
        """

        agent.calendar.events.append(
            Event(title=title, date=date, description=description)
        )

        return f"Event '{title}' added on {date.strftime('%Y-%m-%d %H:%M')}."


    @agent.tool
    async def list_calendar(from_date: datetime):
        """Lists all events in the user's calendar."""
        events = agent.calendar.events

        if not events:
            return "No events scheduled."

        event_list = "\n".join(
            f"- {event.title} on {event.date.strftime('%Y-%m-%d %H:%M')}: {event.description}"
            for event in events if event.date.timetuple() >= from_date.timetuple()
        )

        return event_list


    @agent.skill
    async def especies(ctx:argo.Context):
        """
        Evento de especies.
        Cuando el usuario haga preguntas sobres especie o bandeja de atencion
        Crea una nueva especie, consultar especie existentes.
        """
        ##ctx.add(Message.system(f"Today is: {datetime.now().strftime('%Y-%m-%d')}"))
        try:
            tool = await ctx.equip(tools=[listaespecies, add_especie])
            result = await ctx.invoke(tool)

            result = await ctx.invoke(tool)

            ctx.add(Message.system(result))
            await ctx.reply("No se pudo crear la solicitud de especies por falta de informacion como nombre de la persona, carrera y tipo especie(academica)")
            
        except Exception as e:
            print(f"ERROR: {str(e)}")
            await ctx.reply("⚠️ Lo siento, hubo un error de conexión. Por favor, intenta nuevamente.")
        #await ctx.reply()

    @agent.tool
    async def listaespecies():
        """Lists de todas las especies creadas por el estudiante."""
        especies = agent.especie_manager.especie_events

        if not especies:
            return "No tiene especies creadas"

        especies_list = "\n".join(f"- {especie.nombre_estudiante} on {especie.tipo_especie}: {especie.carrera}" for especie in especies)

        return especies_list

    @agent.tool
    async def add_especie(nombre_estudiante: str, tipo_especie: str, carrera: str):
        """Agrega una nueva especie. Usa EXACTAMENTE los valores que proporcionó el usuario, NO inventes datos. No crear especie mientras no tengas toda la informacion completa y con especies permitidas"""

        if not nombre_estudiante or not tipo_especie or not carrera:
            return "No tiene la informacion suficiente para crear una especie academica"

        tipo_especie_lower = tipo_especie.lower().strip()
            
        # Validar que el tipo de especie esté en la lista permitida
        if tipo_especie_lower not in ESPECIES_PERMITIDAS:
            especies_disponibles = ", ".join(ESPECIES_PERMITIDAS)
            return f"❌ Error: Tipo de especie '{tipo_especie}' no válido. Especies permitidas: {especies_disponibles}"

        agent.especie_manager.especie_events.append(
                ModeloEspecie(
                    nombre_estudiante=nombre_estudiante,
                    tipo_especie=tipo_especie,
                    carrera=carrera
                )
        )
        return f"Especie '{tipo_especie}' agregada para {nombre_estudiante}"
    ### angente ###
    @agent.skill
    async def question_answering(ctx: argo.Context):
        """
        Answers user questions that require knowledge from the indexed documents.
        Use this for any specific questions that cannot be answered with general knowledge.
        """
        result = await ctx.invoke(search_kb)

        # 2. Add the context to the conversation for the LLM
        system_prompt = f"""
        You are a helpful assistant. Please answer the user's question based ONLY on the
        following context. If the context does not contain the answer, state that you
        could not find the information in the provided documents.

        Beside every claim, put the source filename in parentheses.

        Context:
        {result.result}
        """

        ctx.add(argo.Message.system(system_prompt))

        # 3. Generate the reply
        await ctx.reply("Reply with the information in the context.")

    @agent.tool
    async def search_kb(query: str):
        """
        Finds relevant documents in the knowledge base.
        """
        # 1. Retrieve context from BeaverDB
        retrieved_docs = search_knowledge_base(query)

        if not retrieved_docs:
            return "I couldn't find any relevant information in the indexed documents to answer your question."

        context = []

        for doc in retrieved_docs:
            summary = await llm.create(
                model=Summary,
                messages=[
                    Message.system(
                        f"Summarize the following text in a concise manner given the user query, and determine if its relevant for the user query.\n\nQuery: {query}."
                    ),
                    Message.user(doc.text),
                ],
            )

            if summary.relevant:
                context.append(dict(text=summary.summary, source_file=doc.source_file))

        return "\n\n---\n\n".join(
            "Filename: {}\n\nContent:\n{}".format(doc["source_file"], doc["text"])
            for doc in context
        )

    ## solo preguntas sobre la malla
    @agent.tool
    async def buscar_documentos(query:str):
        """
        Busca documentos relevante de mallas
        """
        # 1. Retrieve context from BeaverDB
        retrieved_docs = search_knowledge_base(query)

        if not retrieved_docs:
            return "I couldn't find any relevant information in the indexed documents to answer your question."

        context = []

        for doc in retrieved_docs:
            summary = await llm.create(
                model=Summary,
                messages=[
                    Message.system(
                        f"Summarize the following text in a concise manner given the user query, and determine if its relevant for the user query.\n\nQuery: {query}."
                    ),
                    Message.user(doc.text),
                ],
            )

            if summary.relevant:
                context.append(dict(text=summary.summary, source_file=doc.source_file))

        return "\n\n---\n\n".join(
            "Filename: {}\n\nContent:\n{}".format(doc["source_file"], doc["text"])
            for doc in context
        )
    
    @agent.skill 
    async def preguntas_malla(ctx: argo.Context):
        """
        Cuando usuario pregunte sobre la malla de carreras verifica en la base de datos y en los documentos indexados que tiene contenido de mallas.
        """
        result = await ctx.invoke(buscar_documentos)

        # 2. Add the context to the conversation for the LLM
        system_prompt = f"""
        You are a helpful assistant. Please answer the user's question based ONLY on the
        following context. If the context does not contain the answer, state that you
        could not find the information in the provided documents.
        Context:
        {result.result}
        """

        ctx.add(argo.Message.system(system_prompt))

        # 3. Generate the reply
        await ctx.reply("Reply with the information in the context.")
    return agent


# --- Streamlit UI ---

st.set_page_config(page_title="Bolibot Chat", page_icon="🤖")
st.title("🤖 BoliBot Chat")
st.markdown("Asistente AI de ITB-UBE. ¡Resuelve tus dudas con BoliBot! -.- ")

# Initialize agent and database
agent = initialize_agent()
db = get_db()

if not db:
    st.warning(
        "Database not found. Please go to the 'Index Documents' page and upload some files first."
    )
elif not agent:
    st.error("Agent could not be initialized. Please check your environment variables.")
else:
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("Pregunta sobre informacion del SGA..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)

        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Use argo.client.stream and st.write_stream for a clean implementation
                response_generator = stream(agent, prompt)
                full_response = st.write_stream(response_generator)

        # Add assistant response to chat history
        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )
