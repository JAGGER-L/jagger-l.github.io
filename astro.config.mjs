import { defineConfig } from 'astro/config';

export default defineConfig({
  site: process.env.SITE_URL || 'https://jagger-l.github.io',
  base: process.env.SITE_BASE || '/',
  output: 'static',
  outDir: process.env.JAGGER_INCLUDE_SAMPLES === '1' ? './dist-preview' : './dist',
  trailingSlash: 'ignore',
  devToolbar: { enabled: false },
});
