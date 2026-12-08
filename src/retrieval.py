import json
import logging
from typing import List, Tuple, Dict, Union
from rank_bm25 import BM25Okapi
import pickle
from pathlib import Path
import faiss
from openai import OpenAI
from dotenv import load_dotenv
import os
import numpy as np
from src.reranking import LLMReranker
import hashlib
import pandas as pd
import time

_log = logging.getLogger(__name__)

class BM25Retriever:
    def __init__(self, bm25_db_dir: Path, documents_dir: Path):
        # 初始化BM25检索器，指定BM25索引和文档目录
        self.bm25_db_dir = bm25_db_dir
        self.documents_dir = documents_dir
        
    def retrieve_by_company_name(self, company_name: str, query: str, top_n: int = 3, return_parent_pages: bool = False) -> List[Dict]:
        # 按公司名检索相关文本块，返回BM25分数最高的top_n个块
        document_path = None
        for path in self.documents_dir.glob("*.json"):
            with open(path, 'r', encoding='utf-8') as f:
                doc = json.load(f)
                if doc["metainfo"]["company_name"] == company_name:
                    document_path = path
                    document = doc
                    break
        # 公司名归一化兜底：精确匹配失配时（输入为注册全称/简称变体/错别字等），
        # 经三层匹配（L0 精确/L1 规范化/L2 相似度）修正后按修正名定位文档；
        # 复用 matcher 已构建的文件级映射直接定位，避免二次全量 json.load。
        # 原有精确匹配逻辑保持不变，精确命中的行为与耗时不受影响（纵深防御层）
        if document_path is None:
            # 延迟导入，避免模块加载期的循环依赖风险
            from src.company_matcher import find_company_document, match_company
            matched = match_company(self.documents_dir, company_name)
            if matched is not None and matched.name != company_name:
                doc_path = find_company_document(self.documents_dir, matched.name)
                if doc_path is not None:
                    with open(doc_path, 'r', encoding='utf-8') as f:
                        document = json.load(f)
                    document_path = doc_path
        if document_path is None:
            raise ValueError(f"No report found with '{company_name}' company name.")
        # 加载对应的BM25索引，文件名用 sha1
        bm25_path = self.bm25_db_dir / f"{document['metainfo']['sha1']}.pkl"
        with open(bm25_path, 'rb') as f:
            bm25_index = pickle.load(f)

        # 检索结果实际所属文档的文件名，供引用提取使用（同一公司存在多个文件时可区分来源）
        source_file_name = document.get("metainfo", {}).get("file_name", "")

        # 获取文档内容和BM25索引
        document = document
        chunks = document["content"]["chunks"]
        pages = document["content"]["pages"]
        
        # 计算BM25分数
        tokenized_query = query.split()
        scores = bm25_index.get_scores(tokenized_query)
        
        actual_top_n = min(top_n, len(scores))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:actual_top_n]
        
        retrieval_results = []
        seen_pages = set()
        
        for index in top_indices:
            score = round(float(scores[index]), 4)
            chunk = chunks[index]
            parent_page = next(page for page in pages if page["page"] == chunk["page"])
            
            if return_parent_pages:
                if parent_page["page"] not in seen_pages:
                    seen_pages.add(parent_page["page"])
                    result = {
                        # distance 保留原始 BM25 分数（历史字段名）；
                        # similarity 为统一语义字段：越大越相关（BM25 分数即相关性分数）
                        "distance": score,
                        "similarity": score,
                        "page": parent_page["page"],
                        "text": parent_page["text"],
                        "file_name": source_file_name
                    }
                    retrieval_results.append(result)
            else:
                result = {
                    # distance 保留原始 BM25 分数（历史字段名）；
                    # similarity 为统一语义字段：越大越相关（BM25 分数即相关性分数）
                    "distance": score,
                    "similarity": score,
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "file_name": source_file_name
                }
                retrieval_results.append(result)
        
        return retrieval_results



class VectorRetriever:
    def __init__(self, vector_db_dir: Path, documents_dir: Path, embedding_provider: str = "agicto"):
        # 初始化向量检索器，加载所有向量库和文档
        self.vector_db_dir = vector_db_dir
        self.documents_dir = documents_dir
        self.all_dbs = self._load_dbs()
        # 默认使用 agicto 作为 embedding provider（AGICTO OpenAI 兼容接口）
        self.embedding_provider = embedding_provider.lower()
        self.llm = self._set_up_llm()

    def _set_up_llm(self):
        # 根据 embedding_provider 初始化对应的 LLM 客户端
        load_dotenv()
        if self.embedding_provider == "openai":
            llm = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                timeout=60,  # embedding 调用超时 60 秒，避免服务端挂起时无限等待
                max_retries=2
            )
            return llm
        elif self.embedding_provider == "agicto":
            # 通过 AGICTO 的 OpenAI 兼容接口获取嵌入
            llm = OpenAI(
                api_key=os.getenv("AGICTO_API_KEY"),
                base_url="https://api.agicto.cn/v1",
                timeout=60,  # embedding 调用超时 60 秒，避免 AGICTO 挂起时无限等待
                max_retries=2
            )
            return llm
        else:
            raise ValueError(f"不支持的 embedding provider: {self.embedding_provider}")

    def _get_embedding(self, text: str):
        # 根据 embedding_provider 获取文本的向量表示
        if self.embedding_provider == "openai":
            embedding = self.llm.embeddings.create(
                input=text,
                model="text-embedding-3-large"
            )
            return embedding.data[0].embedding
        elif self.embedding_provider == "agicto":
            # 通过 AGICTO 统一出口获取嵌入（text-embedding-v4）：
            # 带 Redis 缓存（命中直接返回，P99 < 50ms）与固定窗口限流，Redis 异常自动降级
            from src.api_requests import get_embeddings
            embedding = get_embeddings([text], model="text-embedding-v4")[0]
            if embedding is None or len(embedding) == 0:
                raise RuntimeError("AGICTO返回的embedding为空")
            return embedding
        else:
            raise ValueError(f"不支持的 embedding provider: {self.embedding_provider}")

    @staticmethod
    def set_up_llm():
        # 静态方法，初始化OpenAI LLM
        load_dotenv()
        llm = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=60,  # embedding 调用超时 60 秒，避免服务端挂起时无限等待
            max_retries=2
        )
        return llm

    def _load_dbs(self):
        # 加载所有向量库和对应文档，建立映射
        all_dbs = []
        all_documents_paths = list(self.documents_dir.glob('*.json'))
        for document_path in all_documents_paths:
            try:
                with open(document_path, 'r', encoding='utf-8') as f:
                    document = json.load(f)
            except Exception as e:
                _log.error(f"Error loading JSON from {document_path.name}: {e}")
                continue
            # 用 metainfo['sha1'] 拼接 faiss 文件名
            sha1 = document.get('metainfo', {}).get('sha1', None)
            if not sha1:
                _log.warning(f"No sha1 found in metainfo for document {document_path.name}")
                continue
            faiss_path = self.vector_db_dir / f"{sha1}.faiss"
            if not faiss_path.exists():
                _log.warning(f"No matching vector DB found for document {document_path.name} (sha1={sha1})")
                continue
            try:
                vector_db = faiss.read_index(str(faiss_path))
            except Exception as e:
                _log.error(f"Error reading vector DB for {document_path.name}: {e}")
                continue
            report = {
                "name": sha1,
                "vector_db": vector_db,
                "document": document
            }
            all_dbs.append(report)
        return all_dbs

    @staticmethod
    def get_strings_cosine_similarity(str1, str2):
        # 计算两个字符串的余弦相似度（通过嵌入）
        llm = VectorRetriever.set_up_llm()
        embeddings = llm.embeddings.create(input=[str1, str2], model="text-embedding-3-large")
        embedding1 = embeddings.data[0].embedding
        embedding2 = embeddings.data[1].embedding
        similarity_score = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
        similarity_score = round(similarity_score, 4)
        return similarity_score

    def retrieve_by_company_name(self, company_name: str, query: str, llm_reranking_sample_size: int = None, top_n: int = 3, return_parent_pages: bool = False) -> List[Tuple[str, float]]:
        # 按公司名检索相关文本块，返回向量距离最近的top_n个块
        # 直接遍历所有分段 JSON，找到 company_name 匹配的文档
        target_report = None
        # 第一遍：company_name 精确匹配（如年报 company_name="中芯国际"），
        # 精确匹配优先级最高，避免被文件遍历顺序中更早出现的 file_name 模糊匹配遮蔽
        for report in self.all_dbs:
            metainfo = report.get("document", {}).get("metainfo", {})
            if metainfo.get("company_name") == company_name:
                target_report = report
                break
        # 第二遍：精确匹配未命中时，fallback 到 file_name 包含关系
        # （如券商研报 company_name 为券商名，但文件名中含所研究公司名）
        if target_report is None:
            for report in self.all_dbs:
                metainfo = report.get("document", {}).get("metainfo", {})
                if company_name in metainfo.get("file_name", ""):
                    target_report = report
                    break
        # 第三遍：公司名归一化兜底（纵深防御层）——前两遍均失配时，
        # 经三层匹配修正公司名后在已加载库中重扫；候选集与 metainfo.company_name
        # 同源，修正名必然可命中。前两遍精确/文件名包含逻辑保持不变（C1）。
        if target_report is None:
            # 延迟导入，避免模块加载期的循环依赖风险
            from src.company_matcher import match_company
            matched = match_company(self.documents_dir, company_name)
            if matched is not None and matched.name != company_name:
                for report in self.all_dbs:
                    metainfo = report.get("document", {}).get("metainfo", {})
                    if metainfo.get("company_name") == matched.name:
                        target_report = report
                        break
        if target_report is None:
            _log.error(f"No report found with '{company_name}' company name.")
            raise ValueError(f"No report found with '{company_name}' company name.")
        # 取 sha1，直接查找 faiss 文件（不再用 sha1_name，也不做 md5 编码）
        sha1 = target_report["document"]["metainfo"].get("sha1")
        if not sha1:
            raise ValueError(f"No sha1 found in metainfo for company '{company_name}'")
        faiss_path = self.vector_db_dir / f"{sha1}.faiss"
        if not faiss_path.exists():
            raise ValueError(f"No vector DB found for '{company_name}' (sha1: {sha1})")
        document = target_report["document"]
        vector_db = target_report["vector_db"]
        chunks = document["content"]["chunks"]
        pages = document["content"].get("pages", [])
        # 检索结果实际所属文档的文件名，供引用提取使用（同一公司存在多个文件时可区分来源）
        source_file_name = document.get("metainfo", {}).get("file_name", "")
        actual_top_n = min(top_n, len(chunks))
        # 获取 query 的 embedding，支持 openai/dashscope
        embedding = self._get_embedding(query)
        embedding_array = np.array(embedding, dtype=np.float32).reshape(1, -1)
        # 索引为 IndexFlatIP（内积），search 返回的"distances"实为内积相似度：越大越相关
        # （embedding 向量近似单位向量，内积即余弦相似度），与 BM25 分数方向一致
        distances, indices = vector_db.search(x=embedding_array, k=actual_top_n)
        retrieval_results = []
        seen_pages = set()
        for distance, index in zip(distances[0], indices[0]):
            distance = round(float(distance), 4)
            chunk = chunks[index]
            parent_page = None
            if pages:
                parent_page = next((page for page in pages if page["page"] == chunk.get("page")), None)
            if return_parent_pages and parent_page:
                if parent_page["page"] not in seen_pages:
                    seen_pages.add(parent_page["page"])
                    result = {
                        # distance 保留原始内积相似度（历史字段名，易误导为 L2 距离）；
                        # similarity 为统一语义字段：越大越相关（此处即 IndexFlatIP 内积相似度）
                        "distance": distance,
                        "similarity": distance,
                        "page": parent_page["page"],
                        "text": parent_page["text"],
                        "file_name": source_file_name
                    }
                    retrieval_results.append(result)
            else:
                result = {
                    # distance 保留原始内积相似度（历史字段名，易误导为 L2 距离）；
                    # similarity 为统一语义字段：越大越相关（此处即 IndexFlatIP 内积相似度）
                    "distance": distance,
                    "similarity": distance,
                    "page": chunk.get("page", 0),
                    "text": chunk["text"],
                    "file_name": source_file_name
                }
                retrieval_results.append(result)
        return retrieval_results

    def retrieve_all(self, company_name: str) -> List[Dict]:
        # 检索公司所有文本块，返回全部内容
        target_report = None
        for report in self.all_dbs:
            document = report.get("document", {})
            metainfo = document.get("metainfo")
            if not metainfo:
                continue
            if metainfo.get("company_name") == company_name:
                target_report = report
                break
        
        if target_report is None:
            _log.error(f"No report found with '{company_name}' company name.")
            raise ValueError(f"No report found with '{company_name}' company name.")
        
        document = target_report["document"]
        pages = document["content"]["pages"]
        # 检索结果实际所属文档的文件名，供引用提取使用（同一公司存在多个文件时可区分来源）
        source_file_name = document.get("metainfo", {}).get("file_name", "")

        all_pages = []
        for page in sorted(pages, key=lambda p: p["page"]):
            result = {
                "distance": 0.5,
                # retrieve_all 返回全部页面，无相关性排序概念，占位 0.5 保持中性
                "similarity": 0.5,
                "page": page["page"],
                "text": page["text"],
                "file_name": source_file_name
            }
            all_pages.append(result)
            
        return all_pages


class HybridRetriever:
    def __init__(self, vector_db_dir: Path, documents_dir: Path):
        self.vector_retriever = VectorRetriever(vector_db_dir, documents_dir)
        self.reranker = LLMReranker()
        
    def retrieve_by_company_name(
        self, 
        company_name: str, 
        query: str, 
        llm_reranking_sample_size: int = 28,
        documents_batch_size: int = 10,
        top_n: int = 6,
        llm_weight: float = 0.7,
        return_parent_pages: bool = False
    ) -> List[Dict]:
        """
        使用混合检索方法进行检索和重排。
        
        参数：
            company_name: 需要检索的公司名称
            query: 检索查询语句
            llm_reranking_sample_size: 首轮向量检索返回的候选数量
            documents_batch_size: 每次送入LLM重排的文档数
            top_n: 最终返回的重排结果数量
            llm_weight: LLM分数权重（0-1）
            return_parent_pages: 是否返回完整页面（而非分块）
        
        返回：
            经过重排的文档字典列表，包含分数
        """
        t0 = time.time()
        # 首先用向量检索器获取初步结果
        print("[计时] [HybridRetriever] 开始向量检索 ...")
        vector_results = self.vector_retriever.retrieve_by_company_name(
            company_name=company_name,
            query=query,
            top_n=llm_reranking_sample_size,
            return_parent_pages=return_parent_pages
        )
        t1 = time.time()
        print(f"[计时] [HybridRetriever] 向量检索耗时: {t1-t0:.2f} 秒")
        # 使用LLM对结果进行重排
        print("[计时] [HybridRetriever] 开始LLM重排 ...")
        reranked_results = self.reranker.rerank_documents(
            query=query,
            documents=vector_results,
            documents_batch_size=documents_batch_size,
            llm_weight=llm_weight
        )
        t2 = time.time()
        print(f"[计时] [HybridRetriever] LLM重排耗时: {t2-t1:.2f} 秒")
        print(f"[计时] [HybridRetriever] 总耗时: {t2-t0:.2f} 秒")
        return reranked_results[:top_n]
