/**
 * @inkgraph/graph-core: IR schema, port type system and DAG compiler.
 * Spec: docs/architecture.md.
 */
export * from "./schema.js";
export * from "./registry.js";
export { compileGraph, serializePlan, type CompileResult } from "./compiler.js";
