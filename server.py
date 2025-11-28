
import fastmcp
from retrieval import MiniragRetriever

if __name__ == "__main__":
    mcp = fastmcp.FastMCP(name="MiniRAG")
    mini = MiniragRetriever(
        path_to_rag_db="<YOUR_MINIRAG_WORKING_DIRECTORY>",
    )
    mcp.tool(mini.naive_retrieve)
    mcp.tool(mini.smart_retrieve)
    mcp.run(transport="http", host="127.0.0.1", port=2080)
