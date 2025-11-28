from pydantic import BaseModel, Field
from . import generate_strict_json_schema

system_prompt = """
You are a helpful assistant responding to queries about documents provided.

---Goal---

In response to each query, summarize all information in the input documents appropriate for the structured output format, and incorporating any relevant general knowledge.
If you don't know the answer, just say so. Do not make anything up.  Do not include information where the supporting evidence for it is not provided.

---Documents provided---

{content_data}

"""


"""
---Target format---

A json string with fields `answer` and `sources`.  Cite sources of your answer that are evident from the documents provided.
"""

class AnswerWithCitations(BaseModel):
    answer: str = Field(description="The answer to the user's query")
    sources: list[str] = Field(description="Specific source(s) of this answer worth citing, as distilled from the documents")

#AnswerWithCitations.model_config = ConfigDict(strict=True, extra="forbid")
#structured_output_pre = AnswerWithCitations.model_json_schema()
#del structured_output_pre["title"]
#structured_output_pre["strict"] = True
#structured_output = {
#    "type": "json_schema",
#    "json_schema": {
#        "name": "my_schema",
#        "schema": structured_output_pre,
#        "strict": True
#    }
#}
structured_output = generate_strict_json_schema(AnswerWithCitations)
#import pprint
#pprint.pprint(structured_output)


#import pprint
#pprint.pprint(structured_output)from . import generate_strict_json_schema
