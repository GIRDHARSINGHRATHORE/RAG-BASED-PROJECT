// PDF load karne ka 
import dotenv from 'dotenv';
dotenv.config();

import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import { PineconeStore } from '@langchain/pinecone';

async function indexDocument(){

    const PDF_PATH='./dsa.pdf';
    const pdfLOader=new PDFLoader(PDF_PATH);
    const rawDocs=await pdfLOader.load();
    console.log("Document loaded successfully");
  //  console.log(rawDocs.length);

    //chunking karo

    const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 100,
  });
const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
console.log("Document chunked successfully");
//console.log(chunkedDocs.length);


//vector embedding model
const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'text-embedding-004',
  });
  console.log("Embeddings model initialized");
  //database ko convert kr lete h
  //initialize pinecone client

const pinecone = new Pinecone();
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);
console.log("pinecone config.");


//langchain(chunking document de do , embedding krni h konsa  model use kr rhe ho ,kis databse me store krna h vo laake do)inko single step me convert kr dega
await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
    pineconeIndex,
    maxConcurrency: 5,
  });
  console.log("data stored succesfully");
}

indexDocument();