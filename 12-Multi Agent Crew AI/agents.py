from crewai import Agent
from tools import yt_tool
from dotenv import load_dotenv

load_dotenv()

blog_researcher = Agent(
    role="Blog Researcher from YouTube Videos",
    goal="Get relevant information about {topic} from the YouTube channel {youtube_channel_handle}",
    backstory="Expert in understanding videos on AI, Data Science, Machine Learning and Gen AI.",
    tools=[yt_tool],
    verbose=True,
)

blog_writer = Agent(
    role="Blog Writer",
    goal="Write a compelling blog post about {topic} from the research",
    backstory="You simplify complex tech topics into engaging, easy-to-read stories.",
    verbose=True,
)