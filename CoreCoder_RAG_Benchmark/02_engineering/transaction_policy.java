// 事务规范示例
// CoreCoder RAG benchmark code file

// ENG-T01: 订单创建事务超时为3秒。
public static final String RULE_1 = "ENG-T01";

// ENG-T02: 只读查询必须使用readOnly事务。
public static final String RULE_2 = "ENG-T02";

// ENG-T03: 远程HTTP调用不得放在数据库事务内。
public static final String RULE_3 = "ENG-T03";

// ENG-T04: 库存扣减采用REPEATABLE_READ隔离级别。
public static final String RULE_4 = "ENG-T04";
