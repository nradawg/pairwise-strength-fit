#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { runCli } from '../dist/cli.js';

// File descriptor 0 is standard input, so `cat verdicts.jsonl | pairwise-strength-fit` works.
const result = runCli(process.argv.slice(2), (path) => readFileSync(path ?? 0, 'utf8'));
process.stderr.write(result.stderr);
process.stdout.write(result.stdout);
process.exitCode = result.exitCode;
