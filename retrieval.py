from typing import Literal
import asyncio
import json
import importlib
from typing import Any, cast

from minirag import MiniRAG, QueryParam
from minirag.llm.ollama import ollama_embed
from minirag.llm.openai import openai_embed
from minirag.llm.hf import hf_model_complete
from minirag.utils import EmbeddingFunc, truncate_list_by_token_size, cal_path_score_list, edge_vote_path, list_of_list_to_csv
import minirag.operate

import fastmcp
from mcp.types import TextContent
from structure import sample_structured_output


class MiniragRetriever:
    """Brushed up implementation of the minirag retrieval algorithm, along with a simpler naive retrieve.

    Inputs:
        path_to_rag_db(str) is the minirag database that we are retrieving from
        embeddings_provider is in one of {"ollama", "openai_compatible"}
        embeddings_endpoint(str) is the http endpoint of the provider

    """

    Provider = Literal["ollama", "openai_compatible"]

    def __init__(
        self,
        path_to_rag_db:str,
        embeddings_model:str = "nomic-embed-text", #"nomic-ai/nomic-embed-text-v1.5",
        embedding_dim=768,
        max_token_size=2000,
        embeddings_provider:Provider = "ollama", # "openai_compatible",
        embeddings_endpoint: str = "http://localhost:11434", # "http://localhost:8000/v1",
        embeddings_api_key: str = "insert_if_applicable",
        top_k=5,
    ) -> None:
        """Instantiate toolbox along with essential MiniRag instance object and retrieval agent"""
        print(f"Loading RAG database @ [{path_to_rag_db}]...")

        if embeddings_provider == "ollama":
            callable_for_embeddings = lambda texts: ollama_embed(
                texts,
                embed_model=embeddings_model,
                host=embeddings_endpoint,
            )
        else:
            callable_for_embeddings = lambda texts: openai_embed(
                texts,
                model=embeddings_model,
                base_url=embeddings_endpoint,
                api_key=embeddings_api_key,
            )

        self._rag = MiniRAG(
            working_dir=path_to_rag_db,
            llm_model_func=hf_model_complete,
            embedding_func=EmbeddingFunc(
                embedding_dim=embedding_dim,
                max_token_size=max_token_size,
                func = callable_for_embeddings
            ),
            log_level="WARNING",
        )
        self.query_params = QueryParam(top_k=top_k, max_token_for_text_unit=max_token_size, max_token_for_node_context=max_token_size)


    @staticmethod
    def load_prompt_and_schema(prompt_module_name: str) -> tuple[str|None, dict|None]:
        module_name = f"prompts_and_schemas.{prompt_module_name}"
        prompt_module = importlib.import_module(module_name)
        importlib.reload(prompt_module)
        system_prompt = getattr(prompt_module, "system_prompt", None)
        structured_output = getattr(prompt_module, "structured_output", None)
        return system_prompt, structured_output


    async def naive_retrieve(self, query: str, ctx: fastmcp.Context) -> str:
        """Retrieve answer and cited sources from RAG database, potentially sacrificing speed for likelihood of retrieving
        a valid response.

        Args:
            query: the question whose answer we are trying to retrieve, formatted as a question

        Returns:
            answer with list cited sources, as json
        """

        # Retrieve top_k results, truncated to max_token_size tokens
        results = await self._rag.chunks_vdb.query(query, top_k=self.query_params.top_k)
        results_text = ""
        if results:
            chunk_ids = [result["id"] for result in results]
            #print(f"chunk_ids = {chunk_ids}")
            chunks = await self._rag.text_chunks.get_by_ids(chunk_ids)
            truncated_chunks = truncate_list_by_token_size(
                chunks,
                key=lambda x: x["content"],
                max_token_size=self.query_params.max_token_for_text_unit,
            )
            if len(truncated_chunks) < len(chunks):
                print(f"minirag.naive_retrieve(): Truncated retrieved chunks from {len(chunks)} to {len(truncated_chunks)} chunks")
            for chunk in truncated_chunks:
                if isinstance(chunk, dict):
                    results_text = f"{results_text}\nSource: {chunk['full_doc_id']}:\n{chunk['content']}\n"

        # Generate answer by MCP sampling (inference on the client side)
        prompt, schema = MiniragRetriever.load_prompt_and_schema("minirag_answer_after_raw_document_retrieval")
        assert isinstance(prompt, str)
        prompt = prompt.format(content_data=results_text)
        response = await sample_structured_output(ctx, schema, query, system_prompt=prompt)
        assert isinstance(response, TextContent)
        return response.text


    async def smart_retrieve(self, query: str, ctx: fastmcp.Context) -> str:
        """Retrieve answer and cited sources from RAG database with utmost efficiency, using MiniRag retrieval algorithm.

        Args:
            query: the question whose answer we are trying to retrieve, formatted as a question
        """

        # Keyword inference from user query
        TYPE_POOL, _ = await self._rag.chunk_entity_relation_graph.get_types()
        prompt, schema = MiniragRetriever.load_prompt_and_schema("minirag_query_to_keyword")
        assert isinstance(prompt, str)
        prompt = prompt.format(query=query, TYPE_POOL=TYPE_POOL)
        response = await sample_structured_output(ctx, schema, prompt)
        assert isinstance(response, TextContent)
        keywords_data = json.loads(response.text)
        type_keywords = keywords_data.get("answer_type_keywords", [])
        entities_from_query = keywords_data.get("entities_from_query", [])[:self.query_params.top_k]

        # Smart retrieval based on graph context
        context = await self._build_mini_query_context(
            entities_from_query,
            type_keywords,
            query,
        ) or ""
        prompt, schema = MiniragRetriever.load_prompt_and_schema("minirag_answer_after_context_retrieval")
        assert isinstance(prompt, str)
        print(context)
        prompt = prompt.format(context_data = context)
        response = await sample_structured_output(ctx, schema, query, system_prompt=prompt)
        assert isinstance(response, TextContent)
        return response.text


    async def _build_mini_query_context(
        self,
        ent_from_query,
        type_keywords,
        originalquery,
    ):

        imp_ents = []
        nodes_from_query_list = []
        ent_from_query_dict = {}

        for ent in ent_from_query:
            ent_from_query_dict[ent] = []
            results_node = await self._rag.entity_name_vdb.query(ent, top_k=self.query_params.top_k)

            nodes_from_query_list.append(results_node)
            ent_from_query_dict[ent] = [e["entity_name"] for e in results_node]

        candidate_reasoning_path = {}

        for results_node_list in nodes_from_query_list:
            candidate_reasoning_path_new = {
                key["entity_name"]: {"Score": key["distance"], "Path": []}
                for key in results_node_list
            }

            candidate_reasoning_path = {
                **candidate_reasoning_path,
                **candidate_reasoning_path_new,
            }
        for key in candidate_reasoning_path.keys():
            candidate_reasoning_path[key][
                "Path"
            ] = await self._rag.chunk_entity_relation_graph.get_neighbors_within_k_hops(key, 2)
            imp_ents.append(key)

        short_path_entries = {
            name: entry
            for name, entry in candidate_reasoning_path.items()
            if len(entry["Path"]) < 1
        }
        sorted_short_path_entries = sorted(
            short_path_entries.items(), key=lambda x: x[1]["Score"], reverse=True
        )
        save_p = max(1, int(len(sorted_short_path_entries) * 0.2))
        top_short_path_entries = sorted_short_path_entries[:save_p]
        top_short_path_dict = {name: entry for name, entry in top_short_path_entries}
        long_path_entries = {
            name: entry
            for name, entry in candidate_reasoning_path.items()
            if len(entry["Path"]) >= 1
        }
        candidate_reasoning_path = {**long_path_entries, **top_short_path_dict}
        node_datas_from_type = await self._rag.chunk_entity_relation_graph.get_node_from_types(
            type_keywords
        )  # entity_type, description,...

        maybe_answer_list = [n["entity_name"] for n in node_datas_from_type] if node_datas_from_type else []
        imp_ents = imp_ents + maybe_answer_list
        scored_reasoning_path = cal_path_score_list(
            candidate_reasoning_path, maybe_answer_list
        )

        results_edge = await self._rag.relationships_vdb.query(
            originalquery, top_k=len(ent_from_query) * self.query_params.top_k
        )
        goodedge = []
        badedge = []
        for item in results_edge:
            if item["src_id"] in imp_ents or item["tgt_id"] in imp_ents:
                goodedge.append(item)
            else:
                badedge.append(item)
        scored_edged_reasoning_path, pairs_append = edge_vote_path(
            scored_reasoning_path, goodedge
        )
        scored_edged_reasoning_path = await minirag.operate.path2chunk(
            scored_edged_reasoning_path,
            self._rag.chunk_entity_relation_graph,
            pairs_append,
            originalquery,
            max_chunks=3,
        )

        entites_section_list = []
        node_datas = cast(
            list[dict[Any, Any]],
            await asyncio.gather(
                *[
                    self._rag.chunk_entity_relation_graph.get_node(entity_name)
                    for entity_name in scored_edged_reasoning_path.keys()
                ]
            )
        )
        node_datas = [
            {**n, "entity_name": k, "Score": scored_edged_reasoning_path[k]["Score"]}
            for k, n in zip(scored_edged_reasoning_path.keys(), node_datas)
        ]
        for i, n in enumerate(node_datas):
            entites_section_list.append(
                [
                    n["entity_name"],
                    n["Score"],
                    n.get("description", "UNKNOWN"),
                ]
            )
        entites_section_list = sorted(
            entites_section_list, key=lambda x: x[1], reverse=True
        )
        entites_section_list = truncate_list_by_token_size(
            entites_section_list,
            key=lambda x: x[2],
            max_token_size=self.query_params.max_token_for_node_context,
        )

        entites_section_list.insert(0, ["entity", "score", "description"])
        entities_context = list_of_list_to_csv(entites_section_list)

        minirag.operate.scorednode2chunk(ent_from_query_dict, scored_edged_reasoning_path)

        results = await self._rag.chunks_vdb.query(originalquery, top_k=int(self.query_params.top_k / 2))
        chunks_ids = [r["id"] for r in results]
        final_chunk_id = minirag.operate.kwd2chunk(
            ent_from_query_dict, chunks_ids, chunk_nums=int(self.query_params.top_k / 2)
        )

        if not len(nodes_from_query_list):
            return None

        if not len(results_edge):
            return None

        use_text_units = await asyncio.gather(
            *[self._rag.text_chunks.get_by_id(id) for id in final_chunk_id]
        )
        text_units_section_list = [["source", "content"]]

        source_ids = []
        for i, t in enumerate(use_text_units):
            if t is not None:
                source_ids.append(t['full_doc_id'])
                text_units_section_list.append([t['full_doc_id'], t["content"]])
        #text_units_context = list_of_list_to_csv(text_units_section_list)
        sources = '\n'.join(source_ids)
        return f"""
        -----Entities-----
        ```csv
        {entities_context}
        ```
        -----Sources-----
        {sources}
        """
        # ```csv
        # {text_units_context}
        # ```
