from crewai import Crew
from agents import blog_researcher, blog_writer
from task import research_task, write_task

crew = Crew(
    agents=[blog_researcher, blog_writer],
    tasks=[research_task, write_task],
)

result = crew.kickoff(inputs={
    "topic": "AI VS ML VS DL vs Data Science",
    "youtube_channel_handle": "@ApnaCollegeOfficial",
})
print(result)