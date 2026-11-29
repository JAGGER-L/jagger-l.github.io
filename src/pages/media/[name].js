import {readFileSync} from 'node:fs';
import {getArticleAssets} from '../../lib/articles.js';

export function getStaticPaths() {
  return getArticleAssets().map(asset => ({params: {name: asset.name}, props: {asset}}));
}

export function GET({props: {asset}}) {
  return new Response(readFileSync(asset.path), {headers: {'Content-Type': asset.mime}});
}
