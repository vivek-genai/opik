from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
import warnings

load_dotenv()
import opik
from opik.integrations.crewai import track_crewai

# Disable CrewAI's built-in tracing to avoid 401 warnings
# Try multiple environment variable names that might work
os.environ['CREWAI_DISABLE_TRACING'] = 'true'
os.environ['CREWAI_TRACING_DISABLED'] = 'true'

# Configure OPIK
opik.configure(
    api_key=os.getenv("OPIK_API_KEY"),
    use_local=False,
    workspace=os.getenv("OPIK_WORKSPACE", "demo-workspace")
)

print("OPIK configured successfully")

def create_research_agent():
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.3,
        api_key=os.getenv("OPENAI_API_KEY")
    )

    return Agent(
        role='Research Analyst',
        goal='Provide accurate and concise information on given topics',
        backstory=(
            "You are a experienced research analyst who excels at finding "
            "key information and presenting it clearly."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False
    )

def create_research_task(agent: Agent, topic: str):
    """Create a research task"""
    return Task(
        description=f"""
        Research the following topic and provide a brief summary (3-5 sentences):

        Topic: {topic}

        Focus on:
        - Key facts and figures
        - Recent developments
        - Practical implementations
        """,
        agent=agent,
        expected_output="A cocise 3-6 sentence summary with key facts"
    )

def run_research(topic: str):
    """Run the research crew with OPIK tracking"""

    print(f"\n{'='*60}")
    print(f"Starting research on topic: {topic}")
    print(f"{'='*60}\n")

    # create agent and tasks
    agent = create_research_agent()
    task = create_research_task(agent, topic)
    

    # create crew
    crew = Crew(
        agents=[agent],
        tasks=[task],
        verbose=True,
        process=Process.sequential
    )

    # tracking through the dashboard
    track_crewai(crew=crew, project_name=os.getenv("OPIK_PROJECT_NAME", "opik-crewai-eval"))
    # Pass thread_id via opik_args
    args_dict = {
        "trace": {
            "thread_id": "conversation-2",
        },
    }

    result = crew.kickoff(opik_args=args_dict)

    print(f"\n{'='*60}")
    print(f"RESEARCH COMPLETED")
    print(f"{'='*60}\n")

    # Extract the result - crew.kickoff() can return different types depending on CrewAI version
    # Try multiple approaches to get the actual output
    output_text = None
    
    if isinstance(result, str):
        # Direct string result (common in newer CrewAI versions)
        output_text = result
    elif hasattr(result, 'raw'):
        # CrewOutput with raw attribute
        output_text = result.raw
    elif hasattr(result, 'tasks_output') and result.tasks_output:
        # CrewOutput with tasks_output list
        output_text = result.tasks_output[0].raw if hasattr(result.tasks_output[0], 'raw') else str(result.tasks_output[0])
    elif hasattr(result, '__str__'):
        # Fallback: convert to string
        output_text = str(result)
    else:
        # Last resort
        output_text = repr(result)
    
    return {"output": output_text}

def demo_basic_tracking():
    """Run multiple research tasks"""
    topics = [
        "Latest trends in AI agents for 2025",
        "Benefits of observability in LLM applications",
        "Evaluate CrewAI Agents"
    ]

    print(f"\n{'='*60}")
    print("DEMO: Basic OPIK Tracking with CrewAI Agents")
    print(f"{'='*60}\n")
    
    results = []
    for idx, topic in enumerate(topics, 1):
        print(f"\n{'#'*60}")
        print(f"Starting Task {idx}: Research on '{topic}'")
        print(f"{'#'*60}")

        result = run_research(topic)
        results.append({
            "topic": topic,
            "result": result
        })
    
    return results

if __name__=="__main__":
    print(demo_basic_tracking())