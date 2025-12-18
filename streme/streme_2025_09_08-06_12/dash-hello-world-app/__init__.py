from dotenv import load_dotenv
import os

# Automatically load the .env file from the root directory
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dotenv_path = os.path.join(root_dir, ".env")
load_dotenv(dotenv_path)
