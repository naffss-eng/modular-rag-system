import os

def load_and_inspect_document(file_path):
    """
    Loads a text document, calculates basic statistics, and prints a preview.
    Handles file-not-found errors gracefully.
    """
    try:
        # Check if the file exists before attempting to open
        if not os.path.exists(file_path):
            print(f"Error: The file at {file_path} was not found.")
            return None

        # Read the file content
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()

        # Calculate character and word counts
        char_count = len(content)
        word_count = len(content.split())

        # Print the required information
        print(f"File Path: {os.path.abspath(file_path)}")
        print(f"Character Count: {char_count}")
        print(f"Word Count: {word_count}")
        print("\n--- First 500 Characters ---")
        print(content[:500])
        print("----------------------------\n")

        return content

    except Exception as e:
        # Handle unexpected errors (e.g., permission issues)
        print(f"An unexpected error occurred while reading the file: {e}")
        return None

if __name__ == "__main__":
    # Define the relative path to the document
    # Using os.path.join for cross-platform compatibility
    document_path = os.path.join("data", "company_policy.txt")
    
    # Execute the loading and inspection
    load_and_inspect_document(document_path)
