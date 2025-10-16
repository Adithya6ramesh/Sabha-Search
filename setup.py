"""
Setup script for Sabha Search system.
Installs dependencies and sets up the environment.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a shell command and handle errors."""
    print(f"\n📦 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def main():
    """Main setup function."""
    print("🚀 Setting up Sabha Search system...")
    
    # Upgrade pip
    if not run_command(f"{sys.executable} -m pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    requirements_file = Path(__file__).parent / "requirements.txt"
    if requirements_file.exists():
        if not run_command(f"{sys.executable} -m pip install -r {requirements_file}", "Installing requirements"):
            return False
    else:
        print("❌ requirements.txt not found")
        return False
    
    # Create .env file if it doesn't exist
    env_file = Path(__file__).parent / ".env"
    env_example = Path(__file__).parent / ".env.example"
    
    if not env_file.exists() and env_example.exists():
        import shutil
        shutil.copy2(env_example, env_file)
        print("📝 Created .env file from .env.example")
        print("⚠️  Please edit .env file and add your Google API key!")
    
    # Create necessary directories
    directories = ["data", "chroma_db"]
    for dir_name in directories:
        dir_path = Path(__file__).parent / dir_name
        dir_path.mkdir(exist_ok=True)
        print(f"📁 Created directory: {dir_name}")
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Add your Google API key to the .env file")
    print("2. Place your PDF files in the 'data' directory")
    print("3. Run: python ingest_pdfs.py")
    print("4. Run: python query.py --interactive")

if __name__ == "__main__":
    main()