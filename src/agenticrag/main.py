import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from agenticrag.crew import Agenticrag

def run():
    inputs = {
    'question': 'According to the provided PDF about transformers, what are the specific results of the differential transformer experiment?',
    'topic': 'Differential Transformers'
}
    Agenticrag().crew().kickoff(inputs=inputs)

if __name__ == "__main__":
    run()
    
