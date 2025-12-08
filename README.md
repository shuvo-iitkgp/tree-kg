# Tree-KG
implementation of the paper on TREE-KG : An Expandable Knowledge Graph Construction Framework for Knowledge-intensive Domains

## Procedure 

1. **Text Segmentation** - tailored regex patterns to parse textbooks

2. **Bottom Up Summarization** - use LLMs to generate summaries based on texts

3. **Entity and relation extraction** - for each node, descriptions from its parent provide context to analyze child-node relations

4. **Contextual based Convolution** - for each entity v we use LLM to generate definition, detailed description of v

5. **Entity Aggregation** - for each v, we aggregate its neighboring peripheral non-core entities as its children by transforming horizontal edges into vertical ones

6. **Node Embedding** - each node's descriptio is embedded in a vector z 

7. **Entity Deduplication** - merge equivalence entities by sorting candidate pairs and querying LLM to decide if the entities are equal

8. **Edge prediction** - integrates semantic similarity, common neighbors, and common ancestors within a scoring function, refined through iterative LLM evaluation to enhance graph connectivity

9. **Structural Integration** - integrates new textual scores by merging subgraphs via embedding similarity, graph coloring and structural linking top reserve coherence
