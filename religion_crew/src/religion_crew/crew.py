from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew
from dotenv import load_dotenv
import os

load_dotenv()

@CrewBase
class LatestReligionCrew():
  """LatestReligionCrew"""

  agents_config = "config/agents.yaml"

  @agent
  def apologist_agent(self) -> Agent:
    return Agent(
      config=self.agents_config['apologist_agent'], # type: ignore[index]
      verbose=True,
    )

  @agent
  def atheist_agent(self) -> Agent:
    return Agent(
      config=self.agents_config['atheist_agent'], # type: ignore[index]
      verbose=True
    )
  
  @agent
  def judge_agent(self) -> Agent:
    return Agent(
      config=self.agents_config['judge_agent'], # type: ignore[index]
      verbose=True
    )
  @agent
  def aggregator_agent(self) -> Agent:
    return Agent(
      config=self.agents_config['aggregator_agent'], # type: ignore[index]
      verbose=True
    )

religion_crew = LatestReligionCrew()

apologist_agent = religion_crew.apologist_agent()
atheist_agent = religion_crew.atheist_agent()
judge_agent = religion_crew.judge_agent()
aggregator_agent = religion_crew.aggregator_agent()


def create_debate_round(round_number, apologist, atheist, judge):
    """
    Dynamically create a 3-step debate round:
      - Apologist argues
      - Atheist rebuts
      - Judge evaluates
    """
    apologist_task = Task(
        name=f"round_{round_number}_apologist",
        description=f"Apologist argument for round {round_number}",
        expected_output="A 200-word defense of Christianity using logic and evidence.",
        agent=apologist,
        context=[]  # Initialize context as an empty list
    )

    atheist_task = Task(
        name=f"round_{round_number}_atheist",
        description=f"Atheist rebuttal for round {round_number}",
        expected_output="Logical rebuttal pointing out flaws in the Apologist's argument.",
        agent=atheist,
        context=[apologist_task]
    )

    judge_task = Task(
        name=f"round_{round_number}_judge",
        description=f"Judge evaluates round {round_number}.",
        expected_output=(
            "Scores for Clarity, Logic, Evidence, and Persuasiveness (0–10 each), "
            "and reasoning for each score."
        ),
        agent=judge,
        context=[apologist_task, atheist_task]
    )

    return [apologist_task, atheist_task, judge_task]


# Example: create variable number of rounds
def build_debate_workflow(num_rounds, apologist, atheist, judge, aggregator):
    all_tasks = []
    for r in range(1, num_rounds + 1):
        round_tasks = create_debate_round(r, apologist, atheist, judge)

        # Link current round to previous rounds’ outputs
        if r > 1:
            previous_tasks = [t for t in all_tasks]
            for task in round_tasks:
                # Ensure context is a list before extending
                if isinstance(task.context, list):
                    task.context.extend(previous_tasks)
                else:
                    task.context = previous_tasks

        # Explicitly add context to apologist_task
        round_tasks[0].context = [t for t in all_tasks if 'judge' in t.name]

        all_tasks.extend(round_tasks)

    # Aggregate all rounds at the end
    aggregate_task = Task(
        name="aggregate_results",
        description="Aggregate all judge evaluations into a final result.",
        expected_output="Final synthesis and overall winner.",
        agent=aggregator,
        context=[t for t in all_tasks if 'judge' in t.name]  # ✅ pass list directly
    )

    all_tasks.append(aggregate_task)
    return all_tasks

def get_religion_crew(num_rounds = 5):
   
    religion_crew = LatestReligionCrew()

    apologist_agent = religion_crew.apologist_agent()
    atheist_agent = religion_crew.atheist_agent()
    judge_agent = religion_crew.judge_agent()
    aggregator_agent = religion_crew.aggregator_agent()

    # Usage
    crew = Crew(
        agents=[apologist_agent, atheist_agent, judge_agent, aggregator_agent],
        tasks=build_debate_workflow(num_rounds=num_rounds,
                                    apologist=apologist_agent,
                                    atheist=atheist_agent,
                                    judge=judge_agent,
                                    aggregator=aggregator_agent),
        process=Process.sequential
    )

    return crew
    

   
    
   
   


# crew.kickoff()
