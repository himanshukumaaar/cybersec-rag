import json
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_SAMPLE_DOCS = [
    {
        "source_file": "auth_protocols.md",
        "source_path": "auth_protocols.md",
        "heading_path": "Authentication > Kerberos",
        "text": (
            "Kerberos is a network authentication protocol that uses symmetric keys and tickets "
            "instead of sending passwords over the wire. The Key Distribution Center (KDC) "
            "authenticates the client and issues a Ticket Granting Ticket (TGT), which is then "
            "exchanged for service tickets."
        ),
    },
    {
        "source_file": "network_attacks.md",
        "source_path": "network_attacks.md",
        "heading_path": "Network Attacks > ARP Spoofing",
        "text": (
            "ARP spoofing is a man-in-the-middle (MITM) attack on local networks where an attacker "
            "sends falsified ARP messages to associate their MAC address with the IP address of a "
            "legitimate host or gateway, poisoning the ARP cache and intercepting traffic."
        ),
    },
    {
        "source_file": "ports_reference.md",
        "source_path": "ports_reference.md",
        "heading_path": "Common Ports",
        "text": (
            "SSH uses TCP port 22. HTTP uses TCP port 80. HTTPS uses TCP port 443. "
            "SMB uses TCP port 445. Plain LDAP uses port 389, while LDAPS (LDAP over TLS) uses TCP port 636."
        ),
    },
    {
        "source_file": "web_security.md",
        "source_path": "web_security.md",
        "heading_path": "OWASP > SQL Injection",
        "text": (
            "SQL injection happens when untrusted user input is concatenated directly into a query. "
            "Parameterized queries and prepared statements prevent SQL injection by separating SQL "
            "code from user-supplied input data."
        ),
    },
    {
        "source_file": "frameworks.md",
        "source_path": "frameworks.md",
        "heading_path": "Threat Modeling > MITRE ATT&CK",
        "text": (
            "MITRE ATT&CK is a globally accessible knowledge base of adversary tactics, techniques, "
            "and procedures (TTPs) observed in real-world intrusions. Security teams use the matrix "
            "to map detections, threat intelligence, and purple team exercises."
        ),
    },
    {
        "source_file": "enumeration.md",
        "source_path": "enumeration.md",
        "heading_path": "Reconnaissance > Nmap",
        "text": (
            "During active enumeration, service and version detection can be run using the command "
            "`nmap -sV 10.0.0.10`. Adding `-sC` runs default NSE scripts against discovered services."
        ),
    },
]


def load_questions(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def main() -> None:
    from src.ingestion.chunker import TextChunker
    from src.ingestion.embedder import Embedder
    from src.retrieval.vector_store import VectorStore

    questions_path = Path(__file__).resolve().parent / "questions.jsonl"
    questions = load_questions(questions_path)

    with tempfile.TemporaryDirectory(prefix="cybersec_eval_") as tmp_dir:
        embedder = Embedder()
        store = VectorStore(
            db_path=tmp_dir,
            collection_name="cybersec_eval",
            embedder=embedder,
        )
        chunks = TextChunker().chunk_documents(_SAMPLE_DOCS)
        embedded = store.embed_chunks(chunks)
        store.add_documents(embedded)

        pos_scores: list[float] = []
        neg_scores: list[float] = []
        top1_hits = 0
        answerable_count = 0

        for item in questions:
            results = store.similarity_search(item["question"], top_k=3, min_score=-1.0)
            top_score = results[0].score if results else -1.0
            top_source = results[0].metadata.get("source_file") if results else None

            if item["answerable"]:
                answerable_count += 1
                pos_scores.append(top_score)
                hit = top_source == item["expected_source"]
                if hit:
                    top1_hits += 1
                status = "HIT" if hit else f"MISS (got {top_source})"
            else:
                neg_scores.append(top_score)
                status = "NEG"

            print(f"{item['id']:>3} | {status:<20} | score={top_score:.4f} | {item['question']}")

        min_pos = min(pos_scores) if pos_scores else 0.0
        max_neg = max(neg_scores) if neg_scores else 0.0
        recommended = round((min_pos + max_neg) / 2.0, 2) if pos_scores and neg_scores else 0.5

        print()
        print(f"Answerable top-1 accuracy: {top1_hits}/{answerable_count}")
        print(f"Answerable scores: min={min_pos:.4f}, max={max(pos_scores):.4f}")
        print(f"Unanswerable scores: min={min(neg_scores):.4f}, max={max_neg:.4f}")
        print(f"Recommended MIN_SIMILARITY_SCORE midpoint: {recommended:.2f}")

        if pos_scores and neg_scores:
            print()
            print("Threshold sweep:")
            for step in range(20, 85, 5):
                threshold = step / 100.0
                pos_pass = sum(1 for s in pos_scores if s >= threshold)
                neg_block = sum(1 for s in neg_scores if s < threshold)
                print(
                    f"  {threshold:.2f} -> recall={pos_pass}/{len(pos_scores)}, "
                    f"neg_rejected={neg_block}/{len(neg_scores)}"
                )


if __name__ == "__main__":
    main()
