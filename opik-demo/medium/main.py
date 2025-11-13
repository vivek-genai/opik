import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
import opik
from opik.integrations.crewai import track_crewai
from typing import Dict
load_dotenv()

from metrics.custom_metrics import (
    ResearchQualityMetric,
    CompletionMetric,
    RelevanceMetric
)

# Configure OPIK
opik.configure(
    api_key=os.getenv("OPIK_API_KEY"),
    use_local=False,
    workspace=os.getenv("OPIK_WORKSPACE", "demo-workspace")
)

print("OPIK configured successfully\n")
# ======================================

def create_researcher_agent():
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.3
    )
    
    return Agent(
        role='Senior Research Analyst',
        goal='Conduct thorough research and provide comprehensive insights',
        backstory=(
            "You are a senior research analyst with 10+ years of experience. "
            "You excel at finding accurate information, identifying key trends, "
            "and presenting findings in a clear, structured manner."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False
    )

def create_writer_agent():
    """Create a writer agent"""
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.5
    )

    return Agent(
        role='Technical writer',
        goal='Transform research into clear, professional summaries',
        backstory=(
            "You are a skilled technical writer who specializes in making "
            "complex topics accessible. You ensure all content is accurate, "
            "well-structured, and includes specific examples."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False
    )

def create_research_task(researcher: Agent, topic: str):
    """Create a research task"""
    return Task(
        description=f"""
        Research the following topic in depth:

        Topic: {topic}

        Requirements:
        1. Find at least 3 key facts or statistics
        2. Identify recent developments (2024-2025)
        3. Note practical applications or implications
        4. Cite credible sources where possible

        Deliver comprehensive research findings.
        """,
        agent=researcher,
        expected_output="Detailed research findings with facts, trends, and sources"
    )

def create_writing_task(writer: Agent, topic: str):
    """Create a writing task"""
    return Task(
        description=f"""
        Based on the research findings, write a professional summary about: {topic}
        
        Requirements:
        1. 4-6 sentences in length
        2. Include specific facts or statistics
        3. Mention at least one practical application
        4. Use clear, professional language
        5. Ensure accuracy and completeness
        
        Format as a cohesive paragraph.
        """,
        agent=writer,
        expected_output="A well-written 4-6 sentence professional summary with facts"
    )

def run_research_with_evaluation(topic: str, thread_id: str="demo-thread"):
    """
    Run research with OPIK tracking and evaluation
    
    Args:
        topic: Research topic
        thread_id: OPIK thread ID

    Returns:
        Dictionary with result and evaluation scores
    """
    print(f"\n{'='*60}")
    print(f"RESEARCHING: {topic}")
    print(f"{'='*60}\n")

    # Create agents
    researcher = create_researcher_agent()
    writer = create_writer_agent()

    # Create tasks
    research_task = create_research_task(researcher, topic)
    writing_task = create_writing_task(writer, topic)

    # Create crew
    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, writing_task],
        process=Process.sequential,
        verbose=True
    )

    # Track with OPIK
    track_crewai(
        crew=crew,
        project_name="opik-medium-demo"
    )

    # Execute with thread tracking
    opik_args = {
        "trace": {
            "thread_id": thread_id,
            "metadata": {"topic": topic}
        }
    }

    result = crew.kickoff(opik_args=opik_args)

    # Extract output text
    output_text = _extract_output(result)

    print(f"\n{'='*60}")
    print("RESEARCH COMPLETED")
    print(f"{'='*60}\n")

    # EVALUATION PHASE
    print(f"EVALUATING OUTPUT QUALITY...\n")

    # Evaluate the output
    evaluation_results = evaluate_research_output(
        output=output_text,
        topic=topic
    )

    # # Log metrics to OPIK
    # opik.log_metrics({
    #     "topic": topic,
    #     **evaluation_results
    # })

    print_evaluation_results(evaluation_results)
    # ======================================
        
    return {
        "topic": topic,
        "output": output_text,
        "evaluation": evaluation_results
    }


def evaluate_research_output(output: str, topic: str) -> Dict:
    """Evaluate research output using custom metrics"""
    # Initialize metrics
    quality_metric = ResearchQualityMetric()
    compeletion_metric = CompletionMetric()
    relevance_metric = RelevanceMetric()

    # score the output
    quality_score = quality_metric.score(
        output=output,
        input=topic
    )

    completion_score = compeletion_metric.score(
        output=output,
        input=topic
    )

    relevance_score = relevance_metric.score(
        output=output,
        input=topic
    )

    return {
        "quality_score": quality_score.value,
        "quality_reason": quality_score.reason,
        "completion_score": completion_score.value,
        "completion_reason": completion_score.reason,
        "relevance_score": relevance_score.value,
        "relevance_reason": relevance_score.reason,
        "overall_score": (quality_score.value + completion_score.value + relevance_score.value) / 3
    }

def print_evaluation_results(results: Dict):
    """Print evaluation results in a readable format"""
    print("┌" + "─" * 68 + "┐")
    print("│" + " " * 20 + "EVALUATION RESULTS" + " " * 30 + "│")
    print("├" + "─" * 68 + "┤")
    
    print(f"│ Quality Score:    {results['quality_score']:.2f} / 1.00" + " " * 38 + "│")
    print(f"│ Completion Score: {results['completion_score']:.2f} / 1.00" + " " * 38 + "│")
    print(f"│ Relevance Score:  {results['relevance_score']:.2f} / 1.00" + " " * 38 + "│")
    print("├" + "─" * 68 + "┤")
    print(f"│ Overall Score:    {results['overall_score']:.2f} / 1.00" + " " * 38 + "│")
    print("└" + "─" * 68 + "┘\n")
    
    # Print reasons
    print("📝 Evaluation Details:\n")
    print(f"Quality:    {results['quality_reason']}")
    print(f"Completion: {results['completion_reason']}")
    print(f"Relevance:  {results['relevance_reason']}")
    print()


def _extract_output(result) -> str:
    """Extract output text from CrewAI result"""
    if isinstance(result, str):
        return result
    elif hasattr(result, 'raw'):
        return result.raw
    elif hasattr(result, 'tasks_output') and result.tasks_output:
        last_task = result.tasks_output[-1]  # Get final task output
        return last_task.raw if hasattr(last_task, 'raw') else str(last_task)
    elif hasattr(result, '__str__'):
        return str(result)
    else:
        return repr(result)
    


def demo_with_evaluation():
    """Run with multiple topics and evaluation"""
    topics = [
        "AI agent observability best practices",
        "Real-time LLM monitoring in production",
        "Custom metrics for evaluating AI agents"
    ]
    
    print("\n" + "="*70)

    results = []
    for idx, topic in enumerate(topics, 1):
        print(f"\n{'#'*70}")
        print(f"TASK {idx}/{len(topics)}")
        print(f"{'#'*70}")
        
        result = run_research_with_evaluation(
            topic=topic,
            thread_id=f"medium-demo-{idx}"
        )
        results.append(result)
        
        # Add separator between tasks
        if idx < len(topics):
            print("\n" + "─" * 70 + "\n")
    
    # Summary
    print("\n" + "="*70)
    print("COMPLETED SUCCESSFULLY")
    print("="*70)
    
    print("\nSummary Statistics:")
    avg_quality = sum(r['evaluation']['quality_score'] for r in results) / len(results)
    avg_completion = sum(r['evaluation']['completion_score'] for r in results) / len(results)
    avg_relevance = sum(r['evaluation']['relevance_score'] for r in results) / len(results)
    avg_overall = sum(r['evaluation']['overall_score'] for r in results) / len(results)
    
    print(f"   Average Quality Score:    {avg_quality:.2f}")
    print(f"   Average Completion Score: {avg_completion:.2f}")
    print(f"   Average Relevance Score:  {avg_relevance:.2f}")
    print(f"   Average Overall Score:    {avg_overall:.2f}")
    
    print("\n" + "="*70 + "\n")
    
    return results


if __name__ == "__main__":
    demo_with_evaluation()
