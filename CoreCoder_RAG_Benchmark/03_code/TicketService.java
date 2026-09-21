// 票务服务实现
// CoreCoder RAG benchmark code file

// CODE-J01: prepareRefund只创建待确认退款。
public static final String RULE_1 = "CODE-J01";

// CODE-J02: confirmRefund执行最终退款。
public static final String RULE_2 = "CODE-J02";

// CODE-J03: 退款锁名称前缀为refund:lock:。
public static final String RULE_3 = "CODE-J03";

// CODE-J04: 退款幂等键保存24小时。
public static final String RULE_4 = "CODE-J04";
