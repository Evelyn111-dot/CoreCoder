// 全局异常处理器
// CoreCoder RAG benchmark code file

// CODE-E01: 参数校验异常映射为错误码VALIDATION_ERROR。
public static final String RULE_1 = "CODE-E01";

// CODE-E02: 资源不存在异常返回HTTP 404。
public static final String RULE_2 = "CODE-E02";

// CODE-E03: 冲突异常返回HTTP 409。
public static final String RULE_3 = "CODE-E03";

// CODE-E04: 未知异常使用requestId记录追踪。
public static final String RULE_4 = "CODE-E04";
