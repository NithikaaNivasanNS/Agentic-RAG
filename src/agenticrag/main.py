import sys
import os

# Ensure the 'src' directory is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from agenticrag.crew import Agenticrag

def run():
    # The 'question' key must exist here because it's in your YAML
    inputs = {
    'question': 'According to the provided PDF about transformers, what are the specific results of the differential transformer experiment?',
    'topic': 'Differential Transformers'
}
    Agenticrag().crew().kickoff(inputs=inputs)

if __name__ == "__main__":
    run()
    