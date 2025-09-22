#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ARQV30 Enhanced v3.0 - Enhanced AI Manager
Gerenciador de IA com suporte a ferramentas e busca ativa
"""

import os
import logging
import asyncio
import json
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
from dotenv import load_dotenv

# Carregar variáveis de ambiente
load_dotenv()

# Imports condicionais
try:
    import google.generativeai as genai
    from google.generativeai.types import FunctionDeclaration, Tool
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from groq import Groq
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False

# Adicionando suporte ao OpenRouter
try:
    import openai as openrouter_openai
    HAS_OPENROUTER = True
except ImportError:
    HAS_OPENROUTER = False

logger = logging.getLogger(__name__)

class EnhancedAIManager:
    """Gerenciador de IA aprimorado com ferramentas de busca ativa"""

    def __init__(self):
        """Inicializa o gerenciador aprimorado"""
        self.providers = {}
        self.current_provider = None
        self.search_orchestrator = None

        self._initialize_providers()
        self._initialize_search_tools()

        logger.info(f"🤖 Enhanced AI Manager inicializado com {len(self.providers)} provedores")

    def _initialize_providers(self):
        """Inicializa todos os provedores de IA"""

        # Grok-4-fast via OpenRouter (Prioridade 1 - ETAPA 2 PRINCIPAL)
        if HAS_OPENROUTER:
            api_key = os.getenv("OPENROUTER_API_KEY")
            if api_key:
                try:
                    openrouter_client = openrouter_openai.OpenAI(
                        api_key=api_key,
                        base_url="https://openrouter.ai/api/v1"
                    )
                    self.providers["grok"] = {
                        "client": openrouter_client,
                        "model": "x-ai/grok-4-fast:free",  # MODELO PRINCIPAL ETAPA 2
                        "available": True,
                        "supports_tools": False,
                        "priority": 1,
                        "sem_limites_tokens": True,  # SEM LIMITES
                        "max_tokens": None,  # ILIMITADO
                        "role": "etapa2_principal"
                    }
                    logger.info("✅ Grok-4-fast via OpenRouter configurado (ETAPA 2 PRINCIPAL)")
                except Exception as e:
                    logger.error(f"❌ Erro ao configurar Grok-4-fast/OpenRouter: {e}")

        # Gemini (Prioridade 2 - FALLBACK ETAPA 2)
        if HAS_GEMINI:
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key:
                try:
                    genai.configure(api_key=api_key)
                    self.providers["gemini"] = {
                        "client": genai,
                        "model": "gemini-2.0-flash-exp",
                        "available": True,
                        "supports_tools": True,
                        "priority": 2,
                        "sem_limites_tokens": True,  # SEM LIMITES
                        "max_tokens": None,  # ILIMITADO
                        "role": "etapa2_fallback"
                    }
                    logger.info("✅ Gemini 2.0 Flash configurado (ETAPA 2 FALLBACK)")
                except Exception as e:
                    logger.error(f"❌ Erro ao configurar Gemini: {e}")

        # Groq (Prioridade 3 - fallback confiável) - ATUALIZADO PARA MODELO SUPORTADO
        if HAS_GROQ:
            api_key = os.getenv("GROQ_API_KEY")
            if api_key:
                try:
                    self.providers["groq"] = {
                        "client": Groq(api_key=api_key),
                        "model": "llama3-70b-8192", # Modelo atualizado - veja a tabela de depreciações
                        "available": True,
                        "supports_tools": False,
                        "priority": 3
                    }
                    logger.info("✅ Groq Llama configurado")
                except Exception as e:
                    logger.error(f"❌ Erro ao configurar Groq: {e}")

        # OpenAI (Prioridade 4)
        if HAS_OPENAI:
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                try:
                    self.providers["openai"] = {
                        "client": openai.OpenAI(api_key=api_key),
                        "model": "gpt-4o",
                        "available": True, # Habilitado
                        "supports_tools": True,
                        "priority": 4
                    }
                    logger.info("✅ OpenAI GPT-4o configurado")
                except Exception as e:
                    logger.error(f"❌ Erro ao configurar OpenAI: {e}")

    def _initialize_search_tools(self):
        """Inicializa ferramentas de busca"""
        try:
            from services.real_search_orchestrator import real_search_orchestrator
            self.search_orchestrator = real_search_orchestrator
            logger.info("✅ Ferramentas de busca ativa configuradas")
        except ImportError:
            logger.warning("⚠️ Search orchestrator não disponível")

    def _get_best_provider(self, require_tools: bool = False) -> Optional[str]:
        """Seleciona o melhor provedor disponível"""
        available = []

        for name, provider in self.providers.items():
            if not provider["available"]:
                continue

            # Se requer tools, pula provedores que não suportam
            if require_tools and not provider.get("supports_tools", False):
                 # Mas permite Qwen mesmo sem tools como fallback se necessário
                 if name != "openrouter": # Qwen pode ser usado mesmo sem tools se for o único
                    continue

            available.append((name, provider["priority"]))

        if available:
            # Ordena pela prioridade (menor número = maior prioridade)
            available.sort(key=lambda x: x[1])
            return available[0][0]

        # Se nenhum provedor com tools está disponível, mas precisamos de tools
        # Retorna o melhor provedor sem tools
        if require_tools:
            logger.warning("⚠️ Nenhum provedor com tools disponível, usando provedor simples")
            return self._get_best_provider(require_tools=False)

        return None

    async def generate_with_active_search(
        self,
        prompt: str,
        context: str = "",
        session_id: str = None,
        max_search_iterations: int = 3,
        preferred_model: str = None,
        min_processing_time: int = 0
    ) -> str:
        """
        Gera conteúdo com busca ativa - IA pode buscar informações online
        """
        logger.info(f"🔍 Iniciando geração com busca ativa (min_time: {min_processing_time}s)")
        
        # Registrar tempo de início para garantir tempo mínimo
        start_time = datetime.now()

        # Usar modelo preferido se especificado
        if preferred_model == "qwen" and "openrouter" in self.providers and self.providers["openrouter"]["available"]:
            provider_name = "openrouter"
            logger.info(f"🎓 MODO ESPECIALIZAÇÃO: Usando {provider_name} com modelo Sonoma Sky Alpha")
            logger.info(f"🔥 Configurado para análise PROFUNDA com 2M tokens context")
        elif "openrouter" in self.providers and self.providers["openrouter"]["available"]:
             provider_name = "openrouter"
             logger.info(f"🤖 Usando {provider_name} com busca ativa (prioritário)")
        else:
            # Caso contrário, usa a lógica padrão
            provider_name = self._get_best_provider(require_tools=True)
            if not provider_name:
                logger.warning("⚠️ Nenhum provedor com ferramentas disponível - usando fallback")
                return await self.generate_text(prompt + "\n\n" + context)

        provider = self.providers[provider_name]
        logger.info(f"🤖 Usando {provider_name} com busca ativa")

        # Prepara prompt com instruções de busca
        enhanced_prompt = f"""
{prompt}

CONTEXTO DISPONÍVEL:
{context}

INSTRUÇÕES ESPECIAIS:
- Analise o contexto fornecido detalhadamente
- Busque dados atualizados sobre o mercado brasileiro
- Procure por estatísticas, tendências e casos reais
- Forneça insights profundos baseados nos dados disponíveis

IMPORTANTE: Gere uma análise completa mesmo sem ferramentas de busca, baseando-se no contexto fornecido.
"""

        try:
            # Executa geração com ferramentas
            if provider_name == "gemini":
                return await self._generate_gemini_with_tools(enhanced_prompt, max_search_iterations, session_id)
            elif provider_name == "openai":
                return await self._generate_openai_with_tools(enhanced_prompt, max_search_iterations, session_id)
            else:
                # Para Qwen/OpenRouter e outros, usa geração simples
                return await self.generate_text(enhanced_prompt)
        except Exception as e:
            logger.error(f"❌ Erro com {provider_name}: {e}")
            # Fallback para geração simples com Qwen/OpenRouter
            logger.info("🔄 Usando fallback para Qwen/OpenRouter")
            return await self.generate_text(enhanced_prompt)

    async def _generate_gemini_with_tools(
        self,
        prompt: str,
        max_iterations: int,
        session_id: str = None
    ) -> str:
        """Gera com Gemini usando ferramentas"""

        try:
            model = genai.GenerativeModel("gemini-2.0-flash-exp")

            # Define função de busca
            search_function = FunctionDeclaration(
                name="google_search",
                description="Busca informações atualizadas na internet",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Termo de busca"
                        }
                    },
                    "required": ["query"]
                }
            )

            tool = Tool(function_declarations=[search_function])

            # Inicia chat com ferramentas
            chat = model.start_chat(tools=[tool])

            iteration = 0
            conversation_history = []

            while iteration < max_iterations:
                iteration += 1
                logger.info(f"🔄 Iteração {iteration}/{max_iterations}")

                try:
                    # Envia mensagem
                    if iteration == 1:
                        response = chat.send_message(prompt)
                    else:
                        # Continua conversa com resultados de busca
                        response = chat.send_message("Continue a análise com os dados obtidos.")

                    # Verifica se há function calls
                    if response.candidates[0].content.parts:
                        for part in response.candidates[0].content.parts:
                            if part.function_call:
                                function_call = part.function_call

                                if function_call.name == "google_search":
                                    search_query = function_call.args.get("query", "")
                                    logger.info(f"🔍 IA solicitou busca: {search_query}")

                                    # Executa busca real
                                    search_results = await self._execute_real_search(search_query, session_id)

                                    # Envia resultados de volta para a IA
                                    search_response = chat.send_message(
                                        f"Resultados da busca para \'{search_query}\':\n{search_results}"
                                    )

                                    conversation_history.append({
                                        "search_query": search_query,
                                        "search_results": search_results[:1000] # Limita para log
                                    })

                                    continue

                    # Se chegou aqui, é resposta final
                    final_response = response.text

                    logger.info(f"✅ Geração com busca ativa concluída em {iteration} iterações")
                    logger.info(f"🔍 {len(conversation_history)} buscas realizadas")

                    # Garantir tempo mínimo de processamento se especificado
                    if min_processing_time > 0:
                        elapsed_time = (datetime.now() - start_time).total_seconds()
                        if elapsed_time < min_processing_time:
                            remaining_time = min_processing_time - elapsed_time
                            logger.info(f"⏱️ Aguardando {remaining_time:.1f}s para completar tempo mínimo de especialização")
                            await asyncio.sleep(remaining_time)

                    return final_response

                except Exception as e:
                    logger.error(f"❌ Erro na iteração {iteration}: {e}")
                    break

            # Se chegou ao limite de iterações
            logger.warning(f"⚠️ Limite de iterações atingido ({max_iterations})")
            return "Análise realizada com busca ativa, mas processo limitado por iterações."

        except Exception as e:
            logger.error(f"❌ Erro no Gemini com ferramentas: {e}")
            raise

    async def _generate_openai_with_tools(
        self,
        prompt: str,
        max_iterations: int,
        session_id: str = None
    ) -> str:
        """Gera com OpenAI usando ferramentas"""

        try:
            client = self.providers["openai"]["client"]

            # Define função de busca
            tools = [{
                "type": "function",
                "function": {
                    "name": "google_search",
                    "description": "Busca informações atualizadas na internet",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Termo de busca"
                            }
                        },
                        "required": ["query"]
                    }
                }
            }]

            messages = [{"role": "user", "content": prompt}]
            iteration = 0

            while iteration < max_iterations:
                iteration += 1
                logger.info(f"🔄 Iteração OpenAI {iteration}/{max_iterations}")

                try:
                    response = client.chat.completions.create(
                        model=self.providers["openai"]["model"],
                        messages=messages,
                        tools=tools,
                        tool_choice="auto",
                        max_tokens=4000
                    )

                    message = response.choices[0].message

                    # Verifica tool calls
                    if hasattr(message, "tool_calls") and message.tool_calls:
                        tool_call = message.tool_calls[0]

                        if tool_call.function.name == "google_search":
                            args = json.loads(tool_call.function.arguments)
                            search_query = args.get("query", "")

                            logger.info(f"🔍 IA OpenAI solicitou busca: {search_query}")

                            # Executa busca real
                            search_results = await self._execute_real_search(search_query, session_id)

                            # Adiciona à conversa
                            messages.append({
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": tool_call.id,
                                    "type": "function",
                                    "function": {
                                        "name": "google_search",
                                        "arguments": tool_call.function.arguments
                                    }
                                }]
                            })

                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": search_results
                            })

                            continue

                    # Resposta final
                    final_response = message.content
                    logger.info(f"✅ OpenAI geração concluída em {iteration} iterações")
                    return final_response

                except Exception as e:
                    error_msg = str(e)
                    if "429" in error_msg or "quota" in error_msg.lower() or "insufficient_quota" in error_msg.lower():
                        logger.error(f"❌ OpenAI quota excedida: {e}")
                        # Marca OpenAI como indisponível temporariamente
                        self.providers["openai"]["available"] = False
                        logger.info("🔄 Marcando OpenAI como indisponível e tentando outro provedor")

                        # Tenta usar outro provedor como fallback
                        fallback_provider = self._get_best_provider(require_tools=False)
                        if fallback_provider and fallback_provider != "openai":
                            logger.info(f"🔄 Usando {fallback_provider} como fallback para OpenAI")
                            return await self.generate_text(prompt)
                        else:
                            return "OpenAI quota excedida e nenhum provedor alternativo disponível. Por favor, configure uma chave API válida."
                    else:
                        logger.error(f"❌ Erro na iteração OpenAI {iteration}: {e}")
                    break

            return "Análise realizada com OpenAI e busca ativa."

        except Exception as e:
            logger.error(f"❌ Erro no OpenAI com ferramentas: {e}")
            raise

    async def _execute_real_search(self, search_query: str, session_id: str = None) -> str:
        """Executa busca real usando o orquestrador"""

        if not self.search_orchestrator:
            return f"Busca não disponível para: {search_query}"

        try:
            # Executa busca massiva real
            search_results = await self.search_orchestrator.execute_massive_real_search(
                query=search_query,
                context={"ai_requested": True},
                session_id=session_id or "ai_search"
            )

            # Formata resultados para a IA
            formatted_results = self._format_search_results_for_ai(search_results)

            return formatted_results

        except Exception as e:
            logger.error(f"❌ Erro na busca real: {e}")
            return f"Erro na busca para \'{search_query}\': {str(e)}"

    def _format_search_results_for_ai(self, search_results: Dict[str, Any]) -> str:
        """Formata resultados de busca para consumo da IA"""

        formatted = """
RESULTADOS DA BUSCA REAL:
Query: {query}
Fontes encontradas: {total_sources}

""".format(
            query=search_results.get("query", ""),
            total_sources=search_results.get("statistics", {}).get("total_sources", 0)
        )

        # Web results
        web_results = search_results.get("web_results", [])
        if web_results:
            formatted += "=== RESULTADOS WEB ===\n"
            for i, result in enumerate(web_results[:10], 1):
                formatted += f"{i}. {result.get('title', 'Sem título')}\n"
                formatted += f"   URL: {result.get('url', '')}\n"
                formatted += f"   Resumo: {result.get('snippet', '')[:200]}...\n\n"

        # YouTube results
        youtube_results = search_results.get("youtube_results", [])
        if youtube_results:
            formatted += "=== RESULTADOS YOUTUBE ===\n"
            for i, result in enumerate(youtube_results[:5], 1):
                formatted += f"{i}. {result.get('title', 'Sem título')}\n"
                formatted += f"   Canal: {result.get('channel', '')}\n"
                formatted += f"   Views: {result.get('view_count', 0):,}\n"
                formatted += f"   Likes: {result.get('like_count', 0):,}\n\n"

        # Social results
        social_results = search_results.get("social_results", [])
        if social_results:
            formatted += "=== RESULTADOS REDES SOCIAIS ===\n"
            for i, result in enumerate(social_results[:5], 1):
                formatted += f"{i}. {result.get('title', 'Sem título')}\n"
                formatted += f"   Plataforma: {result.get('platform', '')}\n"
                formatted += f"   Engajamento: {result.get('viral_score', 0):.1f}/10\n\n"

        # Conteúdo viral
        viral_content = search_results.get("viral_content", [])
        if viral_content:
            formatted += "=== CONTEÚDO VIRAL ===\n"
            for i, content in enumerate(viral_content[:5], 1):
                formatted += f"{i}. {content.get('title', 'Sem título')}\n"
                formatted += f"   URL: {content.get('url', '')}\n"
                formatted += f"   Plataforma: {content.get('platform', '')}\n"
                formatted += f"   Viral Score: {content.get('viral_score', 0):.1f}/10\n\n"

        # Screenshots
        screenshots = search_results.get("screenshots_captured", [])
        if screenshots:
            formatted += "=== SCREENSHOTS CAPTURADOS ===\n"
            for i, screenshot_path in enumerate(screenshots[:5], 1):
                formatted += f"{i}. {screenshot_path}\n"
            formatted += "\n"

        return formatted

    # Método dummy para 'generate_text' caso seja chamado sem provedor com tools
    async def generate_text(self, prompt: str, max_tokens: int = 50000, temperature: float = 0.7) -> str:
        """Gera texto usando o melhor provedor disponível com fallback automático"""
        
        # Lista de provedores em ordem de prioridade para fallback
        provider_priority = ["gemini", "grok", "groq", "openai"]  # Gemini primeiro por estar funcionando
        
        for provider_name in provider_priority:
            if provider_name not in self.providers or not self.providers[provider_name]["available"]:
                continue
                
            provider = self.providers[provider_name]
            logger.info(f"🤖 Tentando {provider_name} para geração de texto")

            try:
                result = None
                
                if provider_name == "grok" or provider_name == "openrouter":
                    client = provider["client"]
                    response = client.chat.completions.create(
                        model=provider["model"],
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens,
                        temperature=temperature
                    )
                    result = response.choices[0].message.content

                elif provider_name == "gemini":
                    model = genai.GenerativeModel("gemini-2.0-flash-exp")
                    response = model.generate_content(
                        prompt,
                        generation_config=genai.types.GenerationConfig(
                            max_output_tokens=max_tokens,
                            temperature=temperature,
                        )
                    )
                    result = response.text

                elif provider_name == "groq":
                    client = provider["client"]
                    response = client.chat.completions.create(
                        model=provider["model"],
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens,
                        temperature=temperature
                    )
                    result = response.choices[0].message.content

                elif provider_name == "openai":
                    client = provider["client"]
                    response = client.chat.completions.create(
                        model=provider["model"],
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens,
                        temperature=temperature
                    )
                    result = response.choices[0].message.content
                
                # Verificar se o resultado é válido
                if result and len(result.strip()) > 0:
                    logger.info(f"✅ Geração bem-sucedida com {provider_name}")
                    return result.strip()
                else:
                    logger.warning(f"⚠️ {provider_name} retornou resultado vazio, tentando próximo provedor")
                    continue

            except Exception as e:
                logger.error(f"❌ Erro na geração de texto com {provider_name}: {e}")
                continue
        
        # Se chegou aqui, todos os provedores falharam
        logger.error("❌ Todos os provedores falharam")
        return "Erro: Todos os provedores de IA falharam na geração de texto."

    async def process_stage2_analysis(self, session_id: str, produto: str = None, publico_alvo: str = None) -> Dict[str, Any]:
        """
        Processa análise da etapa 2 usando Grok-4-fast + fallback Gemini
        Encontra automaticamente dados consolidados da etapa 1
        SEM LIMITES DE TOKENS
        """
        try:
            logger.info(f"🤖 INICIANDO ETAPA 2: Análise com Grok-4-fast (session: {session_id})")
            
            # 1. ENCONTRAR AUTOMATICAMENTE dados consolidados da etapa 1
            consolidado_data = await self._find_stage1_consolidated_data(session_id)
            
            if not consolidado_data:
                logger.error("❌ Dados consolidados da etapa 1 não encontrados")
                return {'success': False, 'error': 'Dados da etapa 1 não encontrados'}
            
            logger.info(f"✅ Dados consolidados encontrados: {len(consolidado_data.get('dados_consolidados', {}).get('todos_textos_coletados', []))} textos")
            
            # 2. PREPARAR PROMPT COMPLETO - SEM LIMITES
            full_prompt = self._build_unlimited_stage2_prompt(consolidado_data, produto, publico_alvo)
            
            # 3. EXECUTAR com Grok-4-fast (primário)
            try:
                logger.info("🚀 Executando análise com Grok-4-fast (ILIMITADO)")
                result = await self._execute_unlimited_analysis("grok", full_prompt, session_id)
                
                if result and result.get('success'):
                    logger.info("✅ Análise Grok-4-fast concluída com sucesso")
                    return result
                else:
                    logger.warning("⚠️ Grok-4-fast falhou, tentando fallback Gemini")
                    
            except Exception as e:
                logger.error(f"❌ Erro no Grok-4-fast: {e}")
            
            # 4. FALLBACK para Gemini
            try:
                logger.info("🔄 Executando análise com Gemini (FALLBACK ILIMITADO)")
                result = await self._execute_unlimited_analysis("gemini", full_prompt, session_id)
                
                if result and result.get('success'):
                    logger.info("✅ Análise Gemini (fallback) concluída com sucesso")
                    return result
                else:
                    logger.error("❌ Ambos provedores falharam na etapa 2")
                    
            except Exception as e:
                logger.error(f"❌ Erro no Gemini (fallback): {e}")
            
            return {'success': False, 'error': 'Todos os provedores da etapa 2 falharam'}
            
        except Exception as e:
            logger.error(f"❌ Erro na etapa 2: {e}")
            return {'success': False, 'error': str(e)}

    async def _find_stage1_consolidated_data(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Encontra automaticamente dados consolidados da etapa 1"""
        try:
            # Procurar arquivo consolidado padrão
            data_dir = "analyses_data"
            consolidado_file = os.path.join(data_dir, f"CONSOLIDADO_ETAPA1_{session_id}.json")
            
            if os.path.exists(consolidado_file):
                with open(consolidado_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                logger.info(f"✅ Consolidado etapa 1 encontrado: {consolidado_file}")
                return data
            
            # Procurar arquivos RES_BUSCA_*.json como fallback
            for filename in os.listdir(data_dir):
                if filename.startswith("RES_BUSCA_") and filename.endswith(".json"):
                    filepath = os.path.join(data_dir, filename)
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        if data.get('session_id') == session_id:
                            logger.info(f"✅ Dados etapa 1 encontrados em: {filename}")
                            return data
                    except Exception as e:
                        logger.warning(f"⚠️ Erro ao ler {filename}: {e}")
            
            logger.warning(f"⚠️ Nenhum dado consolidado encontrado para session: {session_id}")
            return None
            
        except Exception as e:
            logger.error(f"❌ Erro ao procurar dados consolidados: {e}")
            return None

    def _build_unlimited_stage2_prompt(self, consolidado_data: Dict[str, Any], produto: str = None, publico_alvo: str = None) -> str:
        """Constrói prompt completo para etapa 2 - SEM LIMITES DE TOKENS"""
        
        # Extrair informações básicas
        produto = produto or consolidado_data.get('produto', 'N/A')
        publico_alvo = publico_alvo or consolidado_data.get('publico_alvo', 'N/A')
        
        # Extrair todos os textos coletados
        todos_textos = consolidado_data.get('dados_consolidados', {}).get('todos_textos_coletados', [])
        total_chars = sum(item.get('caracteres', 0) for item in todos_textos)
        
        prompt = f"""
ANÁLISE COMPLETA ETAPA 2 - SEM LIMITES DE TOKENS
=================================================

PRODUTO: {produto}
PÚBLICO-ALVO: {publico_alvo}
DADOS COLETADOS: {len(todos_textos)} fontes, {total_chars:,} caracteres
SESSION ID: {consolidado_data.get('session_id', 'N/A')}

INSTRUÇÕES PARA ANÁLISE ILIMITADA:
- Processar TODOS os dados fornecidos sem exceção
- Gerar análise completa e detalhada
- Identificar insights valiosos para agências de marketing
- Extrair informações relevantes para lançamento digital
- Não há limites de tokens - usar todo o contexto disponível

DADOS CONSOLIDADOS DA ETAPA 1:
"""
        
        # Adicionar TODOS os textos coletados - SEM LIMITES
        for i, item in enumerate(todos_textos, 1):
            fonte = item.get('fonte', 'N/A')
            query = item.get('query', 'N/A')
            conteudo = item.get('conteudo', '')
            
            prompt += f"""

--- FONTE {i}: {fonte} ---
Query: {query}
Conteúdo ({item.get('caracteres', 0)} chars):
{conteudo}

"""
        
        prompt += """

ANÁLISE SOLICITADA:
1. INSIGHTS DE MARKETING: Extrair insights valiosos para agências
2. TENDÊNCIAS IDENTIFICADAS: Padrões e tendências do mercado
3. ESTRATÉGIAS RECOMENDADAS: Sugestões específicas para o produto
4. PÚBLICO-ALVO REFINADO: Análise detalhada do público
5. OPORTUNIDADES DE LANÇAMENTO: Melhores momentos e canais
6. ANÁLISE COMPETITIVA: Insights sobre concorrentes
7. CONTEÚDO VIRAL: Elementos que podem viralizar
8. RECOMENDAÇÕES FINAIS: Ações práticas e específicas

GERE UMA ANÁLISE COMPLETA E DETALHADA USANDO TODOS OS DADOS FORNECIDOS.
"""
        
        return prompt

    async def _execute_unlimited_analysis(self, provider_name: str, prompt: str, session_id: str) -> Dict[str, Any]:
        """Executa análise ilimitada com o provedor especificado"""
        try:
            provider = self.providers.get(provider_name)
            if not provider or not provider.get('available'):
                return {'success': False, 'error': f'Provedor {provider_name} não disponível'}
            
            logger.info(f"🤖 Executando análise ILIMITADA com {provider_name}")
            
            if provider_name == "grok":
                # Grok via OpenRouter
                response = provider["client"].chat.completions.create(
                    model=provider["model"],
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=None,  # ILIMITADO
                    temperature=0.7
                )
                
                analysis_result = response.choices[0].message.content
                
            elif provider_name == "gemini":
                # Gemini
                model = provider["client"].GenerativeModel(provider["model"])
                response = model.generate_content(
                    prompt,
                    generation_config={
                        "max_output_tokens": None,  # ILIMITADO
                        "temperature": 0.7
                    }
                )
                
                analysis_result = response.text
            
            else:
                return {'success': False, 'error': f'Provedor {provider_name} não suportado para etapa 2'}
            
            # Salvar resultado da análise
            result_data = {
                'session_id': session_id,
                'provider_used': provider_name,
                'timestamp': datetime.now().isoformat(),
                'analysis_result': analysis_result,
                'prompt_size_chars': len(prompt),
                'response_size_chars': len(analysis_result),
                'sem_limites': True
            }
            
            # Salvar usando auto_save_manager
            try:
                from services.auto_save_manager import auto_save_manager
                save_result = auto_save_manager.salvar_etapa(
                    f"ANALISE_ETAPA2_{provider_name.upper()}", 
                    result_data, 
                    "analise_completa", 
                    session_id
                )
                logger.info(f"💾 Análise etapa 2 salva: {save_result}")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao salvar análise etapa 2: {e}")
            
            return {
                'success': True,
                'provider': provider_name,
                'analysis': analysis_result,
                'metadata': result_data
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na execução ilimitada com {provider_name}: {e}")
            return {'success': False, 'error': str(e)}


# Instância global
enhanced_ai_manager = EnhancedAIManager()
