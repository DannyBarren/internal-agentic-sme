from crew import create_sme_crew

if __name__ == "__main__":
    print("Testing CrewAI SME bot...\n")
    test_question = "How do we submit a vacation request?"
    crew = create_sme_crew(test_question)
    print(f"Running with question: {test_question}\n")
    result = crew.kickoff()
    print("\n" + "="*60)
    print("FINAL ANSWER:")
    print(result.raw)
    print("="*60)
