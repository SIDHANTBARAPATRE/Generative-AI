from crewai import Task
from agents import blog_researcher, blog_writer

research_task = Task(
    description="Search the YouTube channel {youtube_channel_handle} for videos about {topic} and gather the key information.",
    expected_output="A 3 paragraph report on the video content about {topic}.",
    agent=blog_researcher,
)

write_task = Task(
    description="Write a blog post about {topic} using the research.",
    expected_output="A blog post in markdown with a title, intro, sections and conclusion.",
    agent=blog_writer,
    context=[research_task],
    output_file="new-blog-post.md",
)