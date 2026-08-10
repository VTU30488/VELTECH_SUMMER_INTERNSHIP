from vector_store import create_collection
from ask_bot import ask_bot

def main():

    print("=" * 50)
    print("MY ANIMALS CHATBOT")
    print("=" * 50)

    collection = create_collection()

    print("\nChatbot Ready!")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        answer = ask_bot(question, collection)

        print("\nBot:", answer)
        print()

if __name__ == "__main__":
    main()