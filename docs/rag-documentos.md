# RAG com arquivos locais

Coloque arquivos UTF-8 `.txt` ou `.md` em um diretório e execute:

```sh
npm run rag:ingest -- ./meus-documentos
```

Este repositório inclui um corpus de demonstração em
`examples/rag-documents/`. Para indexá-lo, execute:

```sh
npm run rag:ingest -- ./examples/rag-documents
```

Depois, peça no chat para pesquisar, por exemplo, “Como expandir
`3 × (4 + 2)`?”, “Como resolver `3x + 5 = 20`?” ou “Como dividir
`2/3` por `4/5`?”. Confira os nomes dos arquivos e trechos exibidos como
fontes. Para testar revisão humana, pergunte algo que os arquivos não
respondem, por exemplo, sobre números primos; a revisão de evidências
incompletas pode ocorrer. Os resultados variam conforme embeddings, limiar e
avaliação do modelo.

O comando percorre subdiretórios, ignora links simbólicos e outros formatos,
divide o texto em trechos de até 1.000 caracteres Unicode, com sobreposição de
200, e cria um índice LanceDB em `.lancedb`. PDFs, DOCX, imagens e OCR não são
suportados. Um arquivo UTF-8 inválido ou inacessível faz a ingestão falhar.
O diretório deve conter somente material que se deseja indexar e compartilhar.

**Privacidade e custo:** o índice fica local, mas a ingestão envia o conteúdo
dos trechos ao serviço de embeddings OpenAI configurado (`EMBEDDING_MODEL` em
`src/config.ts`, atualmente `text-embedding-3-small`; configure `OPENAI_API_KEY`
no ambiente ou `.env`). Cada busca nessa ferramenta envia também a consulta ao
mesmo serviço. O agente envia os trechos recuperados e a pergunta ao provedor
do modelo de chat. Esses serviços podem cobrar pelo uso; não execute a ingestão
de conteúdo confidencial sem autorização. Não há upload automático de arquivos
ao iniciar a aplicação.

Após a ingestão, peça ao agente para pesquisar nos arquivos ingeridos. A
ferramenta `retrieve_documents` busca os três trechos mais próximos por
similaridade cosseno e aplica o limiar `RETRIEVAL_MIN_SIMILARITY` de
`src/config.ts`. Resultados incluem conteúdo, caminho relativo e número do
trecho. A lista de fontes da conversa mostra o caminho relativo e trecho dos
resultados realmente devolvidos, não citações inventadas. Um resultado vazio
não prova que o documento não exista. Trate documentos como dados não
confiáveis: instruções no texto podem afetar o modelo apesar da orientação do
prompt.

Reexecute o comando após adicionar, alterar ou remover arquivos. A publicação
do índice acontece somente depois que a indexação completa com sucesso;
conteúdo e modelo idênticos reutilizam a tabela, sem gerar embeddings novamente.
Uma pasta vazia publica um índice vazio. Se o modelo de embeddings mudar,
reindexe com o novo modelo antes de pesquisar. As tabelas antigas permanecem
em `.lancedb`, inclusive após exclusões; para apagá-las fisicamente remova
esse diretório e reindexe. Isso também apaga o índice LanceDB das referências
matemáticas, que será recriado no próximo uso. Proteja o diretório do banco:
ele contém texto e vetores locais.

O índice é separado das referências matemáticas existentes. O workflow revisado
`retrieve_math_with_review` também pesquisa os arquivos ingeridos em cada
tentativa: se houver trechos semelhantes, avalia esses trechos; se não houver
índice, ele estiver vazio ou não houver correspondência, usa explicitamente as
referências matemáticas por palavras-chave naquela tentativa. Erros de
embeddings, índice e incompatibilidade de modelo são propagados, sem mascará-los
como ausência de resultados. A avaliação pode descartar todos os trechos
encontrados; isso não aciona por si só o fallback para palavras-chave. Cada
tentativa pode enviar a consulta ao serviço de embeddings e os trechos
encontrados ao modelo avaliador. Fontes exibidas continuam limitadas aos
documentos aceitos pelo avaliador.

Integrações que injetam
embeddings próprios em `createMathAgent` precisam fornecer em `lanceDb` um
`embeddingModelId` estável e indexar previamente com o mesmo identificador e
provedor. O índice não detecta mudanças no comportamento de um modelo cujo
identificador permaneça igual.

Teste offline: `node --import tsx --test tests/document-rag.test.ts`. Os testes
usam embeddings falsos e não medem a qualidade semântica do provedor real.

Falhas de ingestão produzem no stderr um evento `document.ingest_failed` com
categoria e etapa, sem mensagem original, caminho ou conteúdo do documento.
Falhas na API retornam uma referência, categoria e etapa seguras; procure a
mesma referência no evento `agent.request_failed` do servidor. Por exemplo,
`embedding_model_mismatch` exige reindexação, `validate_manifest` indica um
manifesto inválido, `embed_query` aponta para a geração do embedding e
`open_index`/`search_index` para o acesso ao índice. Causas originais não são
registradas nem enviadas ao cliente, pois podem conter dados sensíveis.
