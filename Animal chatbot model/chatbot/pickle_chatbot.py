# pickle_chatbot.py

import pickle

from config import DB_PATH
from config import COLLECTION_NAME
from config import LLM_MODEL


collection_info = {
    "db_path": DB_PATH,
    "collection_name": COLLECTION_NAME
}

llm_info = {
    "model_name": LLM_MODEL
}

with open("collection.pkl", "wb") as f:
    pickle.dump(collection_info, f)

with open("llm.pkl", "wb") as f:
    pickle.dump(llm_info, f)

print("collection.pkl created successfully!")
print("llm.pkl created successfully!")