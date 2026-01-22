# ai
ai

how to setup

1. install python 3.10.11

2. cd root directory

3. create virtual environment 

command:

python -m venv venv
venv\Scripts\activate

4. install dependency

command:

pip install -r requirements.txt

5. run and test app

command:

uvicorn main:app --reload --host 0.0.0.0 --port 8000

curl -X POST "http://localhost:8000/analyze" \
  -F "file=@test.wav"



GIT Command

gh auth login --web

git config --global user.name "smartvocalcheck"
git config --global user.email "smartvocalcheck@gmail.com"

    