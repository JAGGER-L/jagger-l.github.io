// Build a local review copy with the design samples, separately from the Pages artifact.
process.env.JAGGER_INCLUDE_SAMPLES = '1';
const { build } = await import('astro');
await build({});
