/*
 * helicon_device.h: mixes from a mood and music by a sentence, answered on the device from
 * model files its own server listed. JSON in, JSON out; see helicon_device::json for the
 * requests and answers. Every answer is {"ok": ...} or {"error": {"kind", "message", ...}}.
 *
 * Every pointer may be NULL: a NULL one is an error answer, or nothing done. Strings given are
 * NUL-terminated UTF-8, read only during the call. Strings returned are never NULL; give each
 * back with helicon_string_free. An answerer may be used from any thread, one call at a time.
 * This library makes no network requests and never writes a file.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#ifndef HELICON_DEVICE_H
#define HELICON_DEVICE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HeliconAnswerer HeliconAnswerer;

/* An answerer over the files in folder, from models: {"encoder": {...}, "head": {...}}, each
 * model as GET /api/v1/ai/device lists it. NULL on failure, with *error (if error isn't NULL)
 * set to an error answer. Nothing is read until an answer or helicon_load. Give it back with
 * helicon_answerer_free. */
HeliconAnswerer *helicon_answerer_new(const char *folder, const char *models, char **error);

/* The answer to a request: {"mix": {...}} or {"music_search": {...}}. Loads the models, every
 * file checked by size and SHA-256 first, if they aren't loaded. */
char *helicon_answer(const HeliconAnswerer *answerer, const char *request);

/* Loads the models, every file checked first: {"ok": null} or an error answer. */
char *helicon_load(const HeliconAnswerer *answerer);

/* Drops the models, freeing their memory. */
void helicon_unload(const HeliconAnswerer *answerer);

/* Forgets the genre names' vectors kept. */
void helicon_forget_genres(const HeliconAnswerer *answerer);

/* How a file ({"name", "bytes", "sha256"}) stands in folder, hashed a piece at a time:
 * {"ok": "ready"}, or "missing", "unreadable", "wrong_size", "wrong_checksum". */
char *helicon_check_file(const char *folder, const char *file);

/* Gives back a string this library returned. */
void helicon_string_free(char *text);

/* Gives back an answerer, dropping its models. */
void helicon_answerer_free(HeliconAnswerer *answerer);

#ifdef __cplusplus
}
#endif

#endif
