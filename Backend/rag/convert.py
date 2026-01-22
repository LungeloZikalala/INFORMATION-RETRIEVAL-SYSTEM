import os
import json

def save_txts_to_json(txt_folder_path, output_json_path):
    documents = []
    
    # List all .txt files in the folder
    for filename in os.listdir(txt_folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(txt_folder_path, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                documents.append(content)
    
    # Save the list of documents as a JSON file
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    
    print(f"Saved {len(documents)} documents to {output_json_path}")

# Set paths:
txt_folder = "D:\\RAG\\Backend\\data\\documents_txt"  # your folder with .txt files
json_output = "D:\\RAG\\Backend\\data\\documents.json"  # output JSON file

save_txts_to_json(txt_folder, json_output)