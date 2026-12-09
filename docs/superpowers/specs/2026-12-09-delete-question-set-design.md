# Delete a question set

## Intent

Remove one stored question set so the same file can be imported again under a new link. The SciFact queries were stored from a local path. Importing the same bytes from a URL does not change that link.

## Goals

- `raglab delete-question-set CHECKSUM` deletes one set.
- The checksum is the 12 characters `ingest-questions` prints, or a longer prefix of the sha.
- The command shows the name, the link, and the question count, then asks `[y/N]`.
- Anything but `y` cancels. Deleting the set deletes its questions.

## Non-goals

- A list command.
- Deleting more than one set at a time.
- Skipping the confirmation.

## Approaches

1. **A checksum argument and the same confirmation as `reset`.** Chosen. The checksum is what `ingest-questions` already prints. The store already deletes questions when the set row is deleted.
2. **Delete by link or filename.** Rejected. Two imports can share a filename, and the set identity is the file checksum.
3. **Delete with no question, like removing a file.** Rejected. `reset` asks first, and this delete is permanent.

## Behavior

Upper case and surrounding space are accepted. Fewer than 12 hexadecimal characters is an error and does not open the database. No match, or a prefix that matches more than one set, exits 1 and deletes nothing. PostgreSQL unreachable uses the same "is ./start.sh running?" message as `ingest`.
