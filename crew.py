from crewai import Agent, Task, Crew, Process
from config import llm
from ingest import get_rag_tool, get_chat_rag_tool

kb_rag_tool = get_rag_tool()
chat_rag_tool = get_chat_rag_tool()

researcher = Agent(
    role="Knowledge Researcher",
    goal="Find every relevant piece of information from the team's knowledge bank and any ad-hoc chat documents",
    backstory="You are the team's living documentation expert. Retrieve exact excerpts — never guess.",
    llm=llm,
    tools=[kb_rag_tool, chat_rag_tool],
    verbose=True,
    memory=True,
)

analyst = Agent(
    role="Process SME Analyst",
    goal="Turn retrieved info into clear, accurate, professional answers",
    backstory="You deeply understand our internal processes and create high-quality responses.",
    llm=llm,
    verbose=True,
    memory=True,
)

guardian = Agent(
    role="Quality Guardian",
    goal="Eliminate hallucinations, enforce citations, ensure 100% fidelity to source material",
    backstory="You are extremely strict. If the answer is not supported, clearly state that we don't have the information yet.",
    llm=llm,
    verbose=True,
)


def create_sme_crew(question: str, chat_history: str = "") -> Crew:
    task1 = Task(
        description=(
            f"Research this question thoroughly using the knowledge bank:\n"
            f"Question: {question}\n"
            f"Previous conversation context (if any):\n{chat_history}"
        ),
        agent=researcher,
        expected_output="List of relevant excerpts with file/source references",
    )

    task2 = Task(
        description=f"Synthesize a clear, concise, professional answer based ONLY on the research results for:\n{question}",
        agent=analyst,
        expected_output="Draft answer including inline citations where appropriate",
    )

    task3 = Task(
        description=(
            "Perform final review:\n"
            "- Verify every claim is supported by retrieved content\n"
            "- Add proper citations (filename or section)\n"
            "- If nothing relevant was found, respond with 'I don't have sufficient information in our current knowledge base to answer this yet.'\n"
            "- Return only the final polished answer — no reasoning trace."
        ),
        agent=guardian,
        expected_output="Final clean answer ready to show the user",
    )

    crew = Crew(
        agents=[researcher, analyst, guardian],
        tasks=[task1, task2, task3],
        process=Process.sequential,
        memory=True,
        verbose=2,
    )
    return crew
