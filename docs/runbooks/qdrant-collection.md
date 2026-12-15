# Runbook: Qdrant collection lifecycle

Bayyina never deletes or recreates a collection automatically. This is the manual procedure.

## Inspecting

```
curl -s http://127.0.0.1:6333/collections/bayyina_chunks | jq
python -m scripts.qdrant_status        # prints the manifest diff in words
```

## If the manifest does not match

The application raises `CollectionMismatch` at startup and lists the differences. Nothing is
changed. Choose one:

1. **The code is wrong** (you changed vector size or distance by accident): revert the
   setting. No data is lost.
2. **The change is intended**: rebuild into a new collection.
   ```
   # 1. stop the API
   # 2. export the collection name you want to build
   export BAYYINA_VECTORSTORE__COLLECTION=bayyina_chunks_v2
   # 3. start the API, upload nothing, run the reindex script
   .venv/bin/python -m scripts.reindex --from-sqlite
   # 4. verify counts, then point the API at the new collection
   # 5. only after verification, delete the old collection by hand:
   curl -X DELETE http://127.0.0.1:6333/collections/bayyina_chunks
   ```

## Recovery

Vectors are derived data. If Qdrant is lost, `scripts.reindex --from-sqlite` rebuilds every
chunk's vectors from `chunks.text_normalized` in SQLite. Documents do not need re-uploading
and do not need re-OCR.
