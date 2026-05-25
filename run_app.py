import subprocess
import sys
import os

def main():
    print("Starting Streamlit Dashboard...")
    # Set the working directory to the project root
    project_root = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(project_root, "app.py")
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", app_path], check=True)
    except KeyboardInterrupt:
        print("\nDashboard stopped.")

if __name__ == "__main__":
    main()
