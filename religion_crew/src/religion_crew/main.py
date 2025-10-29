# main.py
from dotenv import load_dotenv
from crew import get_religion_crew
import os

def main():
    load_dotenv()

    print(f"🔑 Using model: {os.getenv('OPENAI_MODEL_NAME', 'gpt-4o')}")
    print("\n🚀 Starting the Christianity vs Atheism Debate...\n")

    # Build and run the debate crew
    crew = get_religion_crew(num_rounds=5)
    result = crew.kickoff()

    # Save results
    with open("debate_results.txt", "w", encoding="utf-8") as f:
        f.write(str(result))

    print("\n✅ Debate completed! Results saved to 'debate_results.txt'")
    print("🧠 Summary:\n", result)

if __name__ == "__main__":
    main()
