-- BRGYSentiSense schema v2
-- Generated from database.py

CREATE TABLE accuracy_ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_code TEXT NOT NULL,
                evaluator_group TEXT NOT NULL,
                sentiment_accuracy INTEGER NOT NULL CHECK(sentiment_accuracy BETWEEN 1 AND 5),
                sector_correctness INTEGER NOT NULL CHECK(sector_correctness BETWEEN 1 AND 5),
                recommendation_relevance INTEGER NOT NULL CHECK(recommendation_relevance BETWEEN 1 AND 5),
                system_usability INTEGER NOT NULL CHECK(system_usability BETWEEN 1 AND 5),
                feedback_notes TEXT,
                created_at TEXT NOT NULL
            );

CREATE TABLE audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT,
                action TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT,
                details_json TEXT,
                created_at TEXT NOT NULL
            );

CREATE TABLE case_status_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id INTEGER NOT NULL,
                old_status TEXT,
                new_status TEXT NOT NULL,
                changed_by TEXT,
                notes TEXT,
                changed_at TEXT NOT NULL,
                FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE CASCADE
            );

CREATE TABLE classifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT,
                task_set TEXT NOT NULL DEFAULT 'sector+sentiment+priority+language',
                sector TEXT NOT NULL CHECK(sector IN (
                    'Health & Sanitation','Public Safety','Public Infrastructure',
                    'Peace & Order','Others / General'
                )),
                sector_confidence REAL CHECK(sector_confidence IS NULL OR (sector_confidence BETWEEN 0 AND 1)),
                sentiment TEXT NOT NULL CHECK(sentiment IN ('Positive','Neutral','Negative')),
                sentiment_confidence REAL CHECK(sentiment_confidence IS NULL OR (sentiment_confidence BETWEEN 0 AND 1)),
                sentiment_score REAL,
                priority TEXT NOT NULL CHECK(priority IN ('Urgent','High','Medium','Low')),
                priority_confidence REAL CHECK(priority_confidence IS NULL OR (priority_confidence BETWEEN 0 AND 1)),
                language TEXT,
                tags_json TEXT,
                is_primary INTEGER NOT NULL DEFAULT 1 CHECK(is_primary IN (0,1)),
                created_at TEXT NOT NULL,
                FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE CASCADE
            );

CREATE TABLE complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_code TEXT UNIQUE,
                raw_text TEXT NOT NULL,
                sector TEXT,
                sentiment TEXT,
                score REAL,
                priority TEXT,
                confidence TEXT,
                model TEXT,
                tags TEXT,
                precedent TEXT,
                status TEXT NOT NULL DEFAULT 'Pending',
                submitted_by TEXT,
                submitted_at TEXT NOT NULL,
                reviewed_by TEXT,
                reviewed_at TEXT,
                admin_notes TEXT,
                resident_token TEXT,
                source TEXT NOT NULL DEFAULT 'Resident_Portal',
                is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0,1)),
                updated_at TEXT
            );

CREATE TABLE human_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id INTEGER,
                case_code TEXT NOT NULL,
                evaluator_group TEXT NOT NULL,
                evaluator_token TEXT,
                sentiment_accuracy INTEGER NOT NULL CHECK(sentiment_accuracy BETWEEN 1 AND 5),
                sector_correctness INTEGER NOT NULL CHECK(sector_correctness BETWEEN 1 AND 5),
                recommendation_relevance INTEGER NOT NULL CHECK(recommendation_relevance BETWEEN 1 AND 5),
                system_usability INTEGER NOT NULL CHECK(system_usability BETWEEN 1 AND 5),
                feedback_notes TEXT,
                legacy_rating_id INTEGER UNIQUE,
                created_at TEXT NOT NULL,
                FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE SET NULL
            );

CREATE TABLE knowledge_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                document_type TEXT,
                reference_code TEXT,
                jurisdiction TEXT NOT NULL DEFAULT 'Naga City, Camarines Sur',
                source_path TEXT,
                version_label TEXT,
                content_hash TEXT,
                is_verified INTEGER NOT NULL DEFAULT 0 CHECK(is_verified IN (0,1)),
                verified_by TEXT,
                verified_at TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(reference_code, version_label)
            );

CREATE TABLE model_experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT,
                task TEXT NOT NULL,
                dataset_name TEXT,
                dataset_size INTEGER,
                train_size INTEGER,
                validation_size INTEGER,
                test_size INTEGER,
                random_seed INTEGER,
                split_strategy TEXT,
                hyperparameters_json TEXT,
                artifact_path TEXT,
                started_at TEXT,
                completed_at TEXT,
                notes TEXT
            );

CREATE TABLE model_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                split TEXT NOT NULL DEFAULT 'test',
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                class_label TEXT,
                recorded_at TEXT NOT NULL,
                FOREIGN KEY (experiment_id) REFERENCES model_experiments(id) ON DELETE CASCADE
            );

CREATE TABLE rag_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recommendation_id INTEGER NOT NULL,
                faithfulness REAL CHECK(faithfulness IS NULL OR (faithfulness BETWEEN 0 AND 1)),
                answer_relevance REAL CHECK(answer_relevance IS NULL OR (answer_relevance BETWEEN 0 AND 1)),
                context_precision REAL CHECK(context_precision IS NULL OR (context_precision BETWEEN 0 AND 1)),
                evaluator_method TEXT NOT NULL DEFAULT 'RAGAS',
                evaluator_version TEXT,
                notes TEXT,
                evaluated_at TEXT NOT NULL,
                FOREIGN KEY (recommendation_id) REFERENCES rag_recommendations(id) ON DELETE CASCADE
            );

CREATE TABLE rag_recommendation_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recommendation_id INTEGER NOT NULL,
                knowledge_source_id INTEGER,
                rank INTEGER,
                retrieval_score REAL,
                excerpt TEXT,
                FOREIGN KEY (recommendation_id) REFERENCES rag_recommendations(id) ON DELETE CASCADE,
                FOREIGN KEY (knowledge_source_id) REFERENCES knowledge_sources(id) ON DELETE SET NULL
            );

CREATE TABLE rag_recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id INTEGER NOT NULL,
                classification_id INTEGER,
                retriever TEXT,
                generator_model TEXT,
                ordinance TEXT,
                precedent TEXT,
                department TEXT,
                sla TEXT,
                retrieved_excerpt TEXT,
                action_plan_json TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                FOREIGN KEY (complaint_id) REFERENCES complaints(id) ON DELETE CASCADE,
                FOREIGN KEY (classification_id) REFERENCES classifications(id) ON DELETE SET NULL
            );

CREATE TABLE schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE,
                password_hash TEXT,
                role TEXT NOT NULL DEFAULT 'resident'
                    CHECK(role IN ('resident','admin','officer','evaluator')),
                display_name TEXT,
                is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0,1)),
                created_at TEXT NOT NULL,
                updated_at TEXT
            );

CREATE INDEX idx_audit_entity ON audit_logs(entity_type, entity_id);

CREATE INDEX idx_classifications_complaint ON classifications(complaint_id, created_at);

CREATE INDEX idx_classifications_priority ON classifications(priority);

CREATE INDEX idx_classifications_sector ON classifications(sector);

CREATE INDEX idx_classifications_sentiment ON classifications(sentiment);

CREATE INDEX idx_complaints_priority ON complaints(priority);

CREATE INDEX idx_complaints_sector ON complaints(sector);

CREATE INDEX idx_complaints_status ON complaints(status);

CREATE INDEX idx_complaints_submitted_at ON complaints(submitted_at);

CREATE INDEX idx_human_eval_case ON human_evaluations(case_code);

CREATE INDEX idx_model_metrics_experiment ON model_metrics(experiment_id);

CREATE INDEX idx_rag_eval_recommendation ON rag_evaluations(recommendation_id);

CREATE INDEX idx_status_history_complaint ON case_status_history(complaint_id, changed_at);

