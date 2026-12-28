import { getArticles } from "../lib/articles.js";
import { normalize } from "../lib/title.js";

export async function GET() {
  const records = (await getArticles()).map(({slug,url,title,date,tags,summary,lead,passages,author}) => ({
    slug,url,title,date,tags:tags.map(normalize),
    corpus:[...new Set([title, ...tags, summary, lead, author, ...passages].map(normalize).filter(Boolean))].join(" ")
  }));
  return new Response(JSON.stringify(records),{headers:{"Content-Type":"application/json; charset=utf-8"}});
}
