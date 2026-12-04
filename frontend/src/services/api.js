export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

async function conversationRequest(path, options, operation) {
  let response

  try {
    response = await fetch(`${API_BASE_URL}${path}`, options)
  } catch {
    throw new Error('Could not connect to the research assistant API.')
  }

  if (!response.ok) {
    let detail = ''
    try {
      detail = (await response.json()).detail || ''
    } catch {
      // Fall back to the HTTP status when the response has no JSON body.
    }
    throw new Error(detail || `Conversation ${operation} failed (HTTP ${response.status}).`)
  }

  if (response.status === 204) return null
  return response.json()
}

export async function createConversation(selectedDocumentIds) {
  return conversationRequest('/conversations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ selected_document_ids: selectedDocumentIds }),
  }, 'creation')
}

export async function getConversations() {
  return conversationRequest('/conversations', undefined, 'list')
}

export async function getConversation(conversationId) {
  return conversationRequest(
    `/conversations/${encodeURIComponent(conversationId)}`,
    undefined,
    'load',
  )
}

export async function updateConversation(conversationId, updates) {
  return conversationRequest(
    `/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updates),
    },
    'update',
  )
}

export async function deleteConversation(conversationId) {
  return conversationRequest(
    `/conversations/${encodeURIComponent(conversationId)}`,
    { method: 'DELETE' },
    'deletion',
  )
}

export async function getDocuments() {
  let response

  try {
    response = await fetch(`${API_BASE_URL}/documents`)
  } catch {
    throw new Error('Could not connect to the research assistant API.')
  }

  if (!response.ok) {
    throw new Error(`Could not load documents (HTTP ${response.status}).`)
  }

  const data = await response.json()
  if (!Array.isArray(data.documents)) {
    throw new Error('The document list response was invalid.')
  }

  return data
}

export async function uploadDocument(file) {
  const formData = new FormData()
  formData.append('file', file)

  let response
  try {
    response = await fetch(`${API_BASE_URL}/documents/upload`, {
      method: 'POST',
      body: formData,
    })
  } catch {
    throw new Error('Could not connect to the research assistant API.')
  }

  if (!response.ok) {
    const messages = {
      400: 'The uploaded file is not a valid PDF.',
      413: 'The PDF exceeds the 15 MB upload limit.',
      422: 'The PDF contains no extractable text.',
      503: 'The indexing service is temporarily unavailable. Please try again.',
    }
    let detail = ''
    try {
      detail = (await response.json()).detail || ''
    } catch {
      // Keep the status-specific message when the response has no JSON body.
    }
    throw new Error(messages[response.status] || detail || `Upload failed (HTTP ${response.status}).`)
  }

  return response.json()
}

export async function askQuestion(question, documentSelection, conversationId = null) {
  const requestBody = { question }

  if (conversationId) {
    requestBody.conversation_id = conversationId
  } else {
    const documentIds = typeof documentSelection === 'string'
      ? [documentSelection]
      : documentSelection

    if (!Array.isArray(documentIds) || documentIds.length === 0) {
      throw new Error('Select at least one document before asking a question.')
    }
    if (documentIds.length === 1) {
      requestBody.document_id = documentIds[0]
    } else {
      requestBody.document_ids = documentIds
    }
  }

  let response

  try {
    response = await fetch(`${API_BASE_URL}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(requestBody),
    })
  } catch {
    throw new Error('Could not connect to the research assistant API.')
  }

  if (!response.ok) {
    const messages = {
      422: 'The question or selected document is invalid.',
      502: 'The language model could not complete the request. Please try again.',
      503: 'Document retrieval is temporarily unavailable. Please try again.',
    }
    let detail = ''
    try {
      detail = (await response.json()).detail || ''
    } catch {
      // Use the status-specific message when the response has no JSON body.
    }
    throw new Error(messages[response.status] || detail || `Question failed (HTTP ${response.status}).`)
  }

  const data = await response.json()
  if (typeof data.answer !== 'string') {
    throw new Error('The answer response was invalid.')
  }

  return data
}

export async function deleteDocument(documentId) {
  let response

  try {
    response = await fetch(
      `${API_BASE_URL}/documents/${encodeURIComponent(documentId)}`,
      { method: 'DELETE' },
    )
  } catch {
    throw new Error('Could not connect to the research assistant API.')
  }

  if (!response.ok) {
    const messages = {
      404: 'This document could not be found. Refresh the library and try again.',
      422: 'The document identifier is invalid.',
      503: 'Document storage is temporarily unavailable. Please try again.',
    }
    let detail = ''
    try {
      detail = (await response.json()).detail || ''
    } catch {
      // Use the status-specific message if the response has no JSON body.
    }
    throw new Error(messages[response.status] || detail || `Deletion failed (HTTP ${response.status}).`)
  }

  return response.json()
}
