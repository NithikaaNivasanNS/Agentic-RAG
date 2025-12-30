from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
import os
from dotenv import load_dotenv

load_dotenv()

# 1. Define the local Brain
local_llm = LLM(
    model="ollama/llama3.2",
    base_url="http://localhost:11434"
)

# 2. Force environment variables
os.environ["OPENAI_API_KEY"] = "NA"
os.environ["OPENAI_API_BASE"] = "http://localhost:11434/v1"

@CrewBase
class Agenticrag():
    # Fix: Use paths relative to this file location
    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    @agent
    def router_Agent(self) -> Agent:
        return Agent(
            config=self.agents_config['router_Agent'],
            llm=local_llm,
            verbose=True
        )

    @agent
    def retriever_Agent(self) -> Agent:
        return Agent(
            config=self.agents_config['retriever_Agent'],
            llm=local_llm,
            verbose=True
        )

    @task
    def router_task(self) -> Task:
        return Task(
            config=self.tasks_config['router_task'],
            llm=local_llm
        )

    @task
    def retriever_task(self) -> Task:
        return Task(
            config=self.tasks_config['retriever_task'],
            llm=local_llm,
            output_file='report.md'
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True
        )